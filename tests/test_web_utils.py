"""SSRF guard, redirect handling and HTML cleaning (no real network)."""

import socket

import pytest

from agentflo import web_utils
from agentflo.web_utils import UnsafeURLError, assert_public_url, fetch_html, fetch_page


def fake_dns(mapping):
    def getaddrinfo(host, port, *a, **kw):
        ip = mapping.get(host)
        if ip is None:
            # literal IPs and numeric forms resolve to themselves, like libc
            return socket.getaddrinfo.__wrapped__(host, port, *a, **kw) if hasattr(
                socket.getaddrinfo, "__wrapped__") else [(2, 1, 6, "", (host, port))]
        return [(2, 1, 6, "", (ip, port))]
    return getaddrinfo


@pytest.mark.parametrize("url", [
    "http://169.254.170.2/v2/credentials",   # ECS task credentials
    "http://169.254.169.254/latest/meta-data/",  # EC2 metadata
    "http://127.0.0.1:8000/health",
    "http://10.60.1.20/",                    # inside the VPC
    "http://192.168.0.1/",
    "http://[::1]/",
    "http://[::ffff:127.0.0.1]/",            # IPv4-mapped IPv6
    "http://2130706433/",                    # decimal-encoded 127.0.0.1
    "http://localhost/",
    "file:///etc/passwd",
    "ftp://example.com/x",
    "gopher://example.com/",
    "http:///nohost",
])
def test_unsafe_urls_are_refused(url):
    with pytest.raises(UnsafeURLError):
        assert_public_url(url)


def test_public_url_is_allowed(monkeypatch):
    monkeypatch.setattr(web_utils.socket, "getaddrinfo", lambda h, p, *a, **k: [(2, 1, 6, "", ("93.184.216.34", p))])
    assert_public_url("https://example.com/page")


def test_hostname_resolving_to_private_ip_is_refused(monkeypatch):
    monkeypatch.setattr(web_utils.socket, "getaddrinfo", lambda h, p, *a, **k: [(2, 1, 6, "", ("10.0.0.7", p))])
    with pytest.raises(UnsafeURLError):
        assert_public_url("https://innocent-looking.example.com/")


def test_any_private_address_among_several_is_enough_to_refuse(monkeypatch):
    infos = [(2, 1, 6, "", ("93.184.216.34", 80)), (2, 1, 6, "", ("127.0.0.1", 80))]
    monkeypatch.setattr(web_utils.socket, "getaddrinfo", lambda h, p, *a, **k: infos)
    with pytest.raises(UnsafeURLError):
        assert_public_url("http://mixed.example.com/")


class FakeResponse:
    def __init__(self, status=200, headers=None, body=b"", ):
        self.status_code = status
        self.headers = headers or {}
        self._body = body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=65536):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i:i + chunk_size]

    def close(self):
        pass


def public_dns(monkeypatch):
    def getaddrinfo(host, port, *a, **k):
        ip = "10.0.0.9" if host == "internal.corp" else "93.184.216.34"
        return [(2, 1, 6, "", (ip, port))]
    monkeypatch.setattr(web_utils.socket, "getaddrinfo", getaddrinfo)


def test_redirect_to_private_address_is_blocked(monkeypatch):
    public_dns(monkeypatch)
    calls = []

    def fake_get(url, **kw):
        calls.append(url)
        assert kw["allow_redirects"] is False  # we must follow redirects ourselves
        return FakeResponse(302, {"Location": "http://internal.corp/admin"})

    monkeypatch.setattr(web_utils.requests, "get", fake_get)
    with pytest.raises(UnsafeURLError):
        fetch_html("https://example.com/redirector")
    assert calls == ["https://example.com/redirector"]  # the private hop was never requested


def test_safe_redirect_is_followed(monkeypatch):
    public_dns(monkeypatch)
    responses = iter([
        FakeResponse(301, {"Location": "/final"}),
        FakeResponse(200, {"Content-Type": "text/html"}, b"<html><title>Done</title><body><main>Hello</main></body></html>"),
    ])
    monkeypatch.setattr(web_utils.requests, "get", lambda url, **kw: next(responses))
    page = fetch_page("https://example.com/start")
    assert page["url"] == "https://example.com/final"
    assert page["title"] == "Done" and page["content"] == "Hello"


def test_redirect_loop_is_cut_off(monkeypatch):
    public_dns(monkeypatch)
    monkeypatch.setattr(web_utils.requests, "get",
                        lambda url, **kw: FakeResponse(302, {"Location": "https://example.com/again"}))
    with pytest.raises(ValueError, match="Too many redirects"):
        fetch_html("https://example.com/loop")


def test_non_html_is_rejected(monkeypatch):
    public_dns(monkeypatch)
    monkeypatch.setattr(web_utils.requests, "get",
                        lambda url, **kw: FakeResponse(200, {"Content-Type": "application/pdf"}, b"%PDF"))
    with pytest.raises(ValueError, match="Not an HTML page"):
        fetch_html("https://example.com/file.pdf")


def test_download_is_capped(monkeypatch):
    public_dns(monkeypatch)
    monkeypatch.setattr(web_utils, "MAX_DOWNLOAD_BYTES", 100_000)
    big = b"<html><body>" + b"x" * 1_000_000 + b"</body></html>"
    monkeypatch.setattr(web_utils.requests, "get",
                        lambda url, **kw: FakeResponse(200, {"Content-Type": "text/html"}, big))
    _, body = fetch_html("https://example.com/huge")
    assert 100_000 <= len(body) < 300_000


def test_clean_html_prefers_main_content_and_strips_chrome():
    html = ("<html><head><title>T</title><script>evil()</script></head><body>"
            "<nav>menu</nav><main><p>Real</p><p>content</p></main><footer>foot</footer></body></html>")
    assert web_utils.clean_html(html) == "Real\ncontent"
    assert web_utils.page_title(html) == "T"


def test_blocked_domains():
    assert web_utils.is_blocked_domain("https://www.youtube.com/watch?v=1")
    assert web_utils.is_blocked_domain("https://old.reddit.com/r/x")
    assert not web_utils.is_blocked_domain("https://example.com/")
