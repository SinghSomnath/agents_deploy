"""
Web helpers shared by the legacy router graph and the new web tools.

The search, HTML-cleaning and crawl logic is carried over from the original
script. Two things are new:

1. SSRF protection. In the original flow every crawled URL came from a
   DuckDuckGo result. With tool calling, the *model* picks the URL, and
   a prompt-injected web page could steer it at internal addresses. On ECS
   Fargate that includes http://169.254.170.2/..., which serves the task's
   AWS credentials. `assert_public_url` refuses anything that resolves to a
   non-public address, and redirects are followed manually so every hop is
   re-checked. (A DNS-rebinding race between this check and the connect is
   theoretically possible; for a stronger guarantee, block egress to private
   ranges in the task's security group too.)
2. A download size cap, so one huge page cannot exhaust task memory.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
from typing import Optional, Union
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from agentflo.settings import (
    BLOCKED_DOMAINS,
    CRAWL_USER_AGENT,
    HTTP_TIMEOUT,
    MAX_DOWNLOAD_BYTES,
    MAX_REDIRECTS,
    WEB_PAGE_MAX_CHARS,
    WEB_SEARCH_MAX_RESULTS,
)

logger = logging.getLogger(__name__)

_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_QUESTION_WORDS = {
    "who", "what", "where", "when", "why", "how", "is", "are", "the", "of", "?",
}


class UnsafeURLError(ValueError):
    """Raised when a URL must not be fetched (bad scheme or non-public host)."""


# ── URL safety ──────────────────────────────────────────────────────────────

def is_blocked_domain(url: str) -> bool:
    """Return True if the URL's domain is in the blocked list."""
    try:
        host = urlparse(url).netloc.lower().lstrip("www.")
        return any(host == d or host.endswith("." + d) for d in BLOCKED_DOMAINS)
    except Exception:
        return False


def assert_public_url(url: str) -> None:
    """Raise UnsafeURLError unless `url` is http(s) and resolves only to public IPs."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise UnsafeURLError(f"Only http/https URLs are allowed (got '{parsed.scheme or 'none'}').")
    host = parsed.hostname
    if not host:
        raise UnsafeURLError("URL has no host.")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise UnsafeURLError(f"Could not resolve host '{host}': {exc}") from exc

    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        mapped = getattr(ip, "ipv4_mapped", None)
        if mapped is not None:
            ip = mapped
        if not ip.is_global:
            raise UnsafeURLError(f"Refusing to fetch non-public address {ip} for host '{host}'.")


# ── Fetching and cleaning ───────────────────────────────────────────────────

def fetch_html(url: str) -> tuple[str, bytes]:
    """
    Fetch an HTML page and return (final_url, body_bytes).

    Redirects are followed manually (up to MAX_REDIRECTS) and every hop is
    validated. Raises UnsafeURLError for unsafe targets, ValueError for
    non-HTML responses, requests exceptions for network/HTTP failures.
    """
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        assert_public_url(current)
        resp = requests.get(
            current,
            timeout=HTTP_TIMEOUT,
            headers={"User-Agent": CRAWL_USER_AGENT},
            allow_redirects=False,
            stream=True,
        )
        try:
            if resp.status_code in _REDIRECT_STATUSES and resp.headers.get("Location"):
                current = urljoin(current, resp.headers["Location"])
                continue

            resp.raise_for_status()
            content_type = resp.headers.get("Content-Type", "")
            if "text/html" not in content_type:
                raise ValueError(f"Not an HTML page (Content-Type: {content_type or 'unknown'}).")

            body = bytearray()
            for chunk in resp.iter_content(chunk_size=65536):
                body.extend(chunk)
                if len(body) >= MAX_DOWNLOAD_BYTES:
                    logger.info("Truncating download of %s at %d bytes", current, MAX_DOWNLOAD_BYTES)
                    break
            return current, bytes(body)
        finally:
            resp.close()

    raise ValueError(f"Too many redirects (more than {MAX_REDIRECTS}).")


def clean_html(html: Union[str, bytes]) -> str:
    """
    Strip HTML tags and collapse whitespace.
    Tries to pull <article> / <main> first for cleaner text; falls back to <body>.
    """
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(["script", "style", "nav", "header", "footer",
                     "aside", "form", "noscript", "iframe"]):
        tag.decompose()

    container = (
        soup.find("article")
        or soup.find("main")
        or soup.find("div", {"id": re.compile(r"content|main|article", re.I)})
        or soup.body
    )

    raw_text = (container or soup).get_text(separator="\n")
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    return "\n".join(lines)


def page_title(html: Union[str, bytes]) -> str:
    """Extract <title> text from HTML."""
    soup = BeautifulSoup(html, "lxml")
    tag = soup.find("title")
    return tag.get_text(strip=True) if tag else "Untitled"


def fetch_page(url: str, max_chars: int = WEB_PAGE_MAX_CHARS) -> Optional[dict]:
    """
    Fetch + parse one page. Returns {url, title, content} or None if the page
    is empty. Raises on unsafe URLs and fetch failures (callers decide how to
    report them).
    """
    final_url, body = fetch_html(url)
    text = clean_html(body)
    if not text.strip():
        return None
    return {"url": final_url, "title": page_title(body), "content": text[:max_chars]}


# ── Search ──────────────────────────────────────────────────────────────────

def ddg_search(query: str, max_results: int = WEB_SEARCH_MAX_RESULTS) -> list[dict]:
    """
    DuckDuckGo text search with the original's fallbacks (retry without '?',
    then with key terms only). Returns raw DDG result dicts
    ({title, href, body}); returns [] on failure.
    """
    from duckduckgo_search import DDGS

    clean_query = " ".join(query.strip().split())
    logger.info("Cleaned query: '%s' (original: '%s')", clean_query, query)

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(clean_query, max_results=max_results * 2))

            if not results and "?" in clean_query:
                query_no_qmark = clean_query.replace("?", "").strip()
                logger.info("No results found, retrying without '?': %s", query_no_qmark)
                results = list(ddgs.text(query_no_qmark, max_results=max_results * 2))

            if not results:
                key_terms = " ".join(
                    word for word in clean_query.split()
                    if word.lower() not in _QUESTION_WORDS
                )
                if key_terms and key_terms != clean_query:
                    logger.info("No results found, retrying with key terms: %s", key_terms)
                    results = list(ddgs.text(key_terms, max_results=max_results * 2))
    except Exception as exc:
        logger.error("DuckDuckGo search failed: %s", exc)
        return []

    logger.info("DuckDuckGo returned %d raw results for query: %s", len(results), clean_query)
    return results


def web_search_results(query: str, max_results: int = WEB_SEARCH_MAX_RESULTS) -> list[dict]:
    """
    Search and return clean candidates: [{url, title, snippet}], with blocked
    domains and duplicates removed. No pages are fetched.
    """
    out: list[dict] = []
    seen: set[str] = set()
    for r in ddg_search(query, max_results=max_results):
        url = r.get("href", "")
        if not url or url in seen or is_blocked_domain(url):
            continue
        seen.add(url)
        out.append({
            "url": url,
            "title": r.get("title", "") or "Untitled",
            "snippet": (r.get("body", "") or "")[:300],
        })
        if len(out) >= max_results * 2:
            break
    return out


# ── Legacy one-shot crawl (used by the original router graph) ───────────────

def search_and_crawl(query: str, max_results: int = WEB_SEARCH_MAX_RESULTS) -> list[dict]:
    """
    1. Run a DuckDuckGo text search for *query*.
    2. Filter blocked domains.
    3. Fetch each page (SSRF-checked).
    4. Clean the HTML to plain text.
    5. Return a list of dicts: {url, title, content, snippet}.
    """
    crawled: list[dict] = []

    for result in ddg_search(query, max_results=max_results):
        if len(crawled) >= max_results:
            break

        url: str = result.get("href", "")
        ddg_snippet: str = result.get("body", "")

        if not url or is_blocked_domain(url):
            logger.debug("Skipping blocked/empty URL: %s", url)
            continue

        try:
            page = fetch_page(url)
        except Exception as exc:
            logger.warning("Failed to fetch %s: %s", url, exc)
            continue

        if page is None:
            logger.debug("Empty text after cleaning for %s", url)
            continue

        crawled.append({
            "url": url,
            "title": page["title"],
            "content": page["content"],
            "snippet": ddg_snippet[:300],
        })
        logger.info("Crawled (%d/%d): %s", len(crawled), max_results, url)

    logger.info("Web crawl finished — %d pages collected", len(crawled))
    return crawled
