"""
Per-request context.

The supervisor and its specialists talk to the model in plain text, but the
API response still has to return structured evidence (retrieved chunks,
crawled pages) and say which agents ran. Tools therefore *record* what they
retrieve into a RequestContext, and the endpoint reads it back afterwards.

The context lives in a ContextVar. LangGraph runs tools in worker threads
using copied contexts; the copy still points at the same RequestContext
object, so appends made by tools in those threads are visible to the caller.
Mutations go through a lock because the supervisor may run the PDF and web
specialists in parallel.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

from agentflo.settings import PDF_AGENT_NAME, WEB_AGENT_NAME, WEB_SEARCH_MAX_RESULTS


@dataclass
class RequestContext:
    # Limits that come from the API request (QuestionRequest)
    top_k: int = 4
    max_web_results: int = WEB_SEARCH_MAX_RESULTS

    # Evidence, in the same shape the original graph produced
    retrieved_docs: list[dict] = field(default_factory=list)
    crawled_pages: list[dict] = field(default_factory=list)
    agents_called: list[str] = field(default_factory=list)

    # Bookkeeping
    _snippets: dict[str, str] = field(default_factory=dict, repr=False)
    _crawl_cache: dict[str, str] = field(default_factory=dict, repr=False)
    _crawl_slots_used: int = field(default=0, repr=False)
    _seen_keys: dict[Any, dict] = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ── evidence ────────────────────────────────────────────────────────────

    def add_pdf_chunks(self, docs: list) -> list[dict]:
        """Record AstraDB chunks. Returns the canonical records (deduplicated)."""
        out: list[dict] = []
        with self._lock:
            for doc in docs:
                meta = dict(doc.metadata or {})
                key = (
                    "pdf",
                    meta.get("file_sha256") or meta.get("source"),
                    meta.get("page"),
                    meta.get("chunk"),
                    doc.page_content[:80],
                )
                existing = self._seen_keys.get(key)
                if existing is not None:
                    out.append(existing)
                    continue
                record = {
                    "content": doc.page_content,
                    "metadata": meta,
                    "source": (
                        f"AstraDB | {meta.get('source', 'unknown')} "
                        f"p.{meta.get('page', '?')}"
                    ),
                    "rank": len(self.retrieved_docs) + 1,
                }
                self._seen_keys[key] = record
                self.retrieved_docs.append(record)
                out.append(record)
        return out

    def remember_snippets(self, results: list[dict]) -> None:
        """Remember search-result snippets so crawled pages can report them."""
        with self._lock:
            for r in results:
                self._snippets.setdefault(r["url"], r.get("snippet", ""))

    def get_cached_crawl(self, url: str) -> Optional[str]:
        with self._lock:
            return self._crawl_cache.get(url)

    def reserve_crawl_slot(self) -> bool:
        """Claim one of the `max_web_results` page-crawl slots. False if none left."""
        with self._lock:
            if self._crawl_slots_used >= self.max_web_results:
                return False
            self._crawl_slots_used += 1
            return True

    def release_crawl_slot(self) -> None:
        """Give a slot back (the fetch failed, so it should not count)."""
        with self._lock:
            self._crawl_slots_used = max(0, self._crawl_slots_used - 1)

    def add_web_page(self, url: str, title: str, content: str, formatted: str) -> None:
        """Record a successfully crawled page and cache its text for reuse."""
        with self._lock:
            if url in self._crawl_cache:
                return
            self._crawl_cache[url] = formatted
            snippet = self._snippets.get(url) or content[:300]
            self.retrieved_docs.append({
                "content": content,
                "metadata": {"url": url, "title": title},
                "source": f"Web | {title} ({url})",
                "rank": len(self.retrieved_docs) + 1,
            })
            self.crawled_pages.append({
                "url": url,
                "title": title,
                "snippet": snippet[:300],
            })

    # ── agents ──────────────────────────────────────────────────────────────

    def record_agent_call(self, agent_name: str) -> None:
        with self._lock:
            if agent_name not in self.agents_called:
                self.agents_called.append(agent_name)

    def route_decision(self) -> str:
        """
        Label compatible with the original `route_decision` field:
        ASTRADB, WEB_CRAWL, ASTRADB+WEB_CRAWL, or NONE.
        """
        parts = []
        if PDF_AGENT_NAME in self.agents_called:
            parts.append("ASTRADB")
        if WEB_AGENT_NAME in self.agents_called:
            parts.append("WEB_CRAWL")
        return "+".join(parts) if parts else "NONE"


_current: ContextVar[Optional[RequestContext]] = ContextVar(
    "agentflo_request_context", default=None
)


def get_request_context() -> RequestContext:
    """
    The active request's context. Outside a request (a unit test calling a
    tool directly, say) a detached default is returned so tools still work;
    whatever they record is simply discarded.
    """
    ctx = _current.get()
    return ctx if ctx is not None else RequestContext()


@contextmanager
def request_scope(
    top_k: int = 4,
    max_web_results: int = WEB_SEARCH_MAX_RESULTS,
) -> Iterator[RequestContext]:
    """Activate a fresh RequestContext for the duration of one API request."""
    ctx = RequestContext(top_k=top_k, max_web_results=max_web_results)
    token = _current.set(ctx)
    try:
        yield ctx
    finally:
        _current.reset(token)
