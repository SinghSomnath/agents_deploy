"""
Tests for the tools, the specialist agents and the supervisor.

A scripted fake LLM replays tool calls, so these run offline and
deterministically. They verify the plumbing (tool schemas, delegation,
parallel specialists, evidence capture, budgets, error handling), not the
real model's judgment; that needs an evaluation set against a live model.
"""

import threading

import pytest

from agentflo import context as ctxmod
from agentflo.agents.supervisor import build_supervisor, default_experts
from agentflo.context import request_scope
from agentflo.runner import run_supervisor
from agentflo.tools import crawl_page, search_pdf_knowledge, web_search
from fakes import FakeDoc, FakeVectorStore, ScriptedChatModel, ai, tool_call


# ── fixtures ────────────────────────────────────────────────────────────────

PDF_DOCS = [
    FakeDoc("Revenue grew 12% in FY24.", source="report.pdf", page=3, chunk=1, file_sha256="abc"),
    FakeDoc("Headcount reached 540.", source="report.pdf", page=4, chunk=1, file_sha256="abc"),
]


@pytest.fixture
def vector_store(monkeypatch):
    store = FakeVectorStore(docs=PDF_DOCS)
    monkeypatch.setattr("agentflo.tools.pdf_tools.get_vector_store", lambda: store)
    return store


@pytest.fixture
def web(monkeypatch):
    """Fake the network: one search result list and one fetchable page."""
    results = [
        {"url": "https://news.example.com/a", "title": "News A", "snippet": "snippet A"},
        {"url": "https://news.example.com/b", "title": "News B", "snippet": "snippet B"},
        {"url": "https://news.example.com/c", "title": "News C", "snippet": "snippet C"},
    ]
    monkeypatch.setattr("agentflo.tools.web_tools.web_search_results", lambda q, max_results=5: results)

    def fake_fetch(url, max_chars=4000):
        return {"url": url, "title": f"Title of {url[-1]}", "content": f"Body text of {url}"}

    monkeypatch.setattr("agentflo.tools.web_tools.fetch_page", fake_fetch)
    return results


def build_team(supervisor_script, pdf_script=None, web_script=None):
    pdf_llm = ScriptedChatModel(script=pdf_script or [ai("pdf answer")])
    web_llm = ScriptedChatModel(script=web_script or [ai("web answer")])
    sup_llm = ScriptedChatModel(script=supervisor_script)

    experts = default_experts(sup_llm)
    # give each specialist its own scripted model
    from agentflo.agents.pdf_agent import build_pdf_agent
    from agentflo.agents.web_agent import build_web_agent

    experts[0].agent = build_pdf_agent(pdf_llm)
    experts[1].agent = build_web_agent(web_llm)
    return build_supervisor(sup_llm, experts), sup_llm


# ── tool schemas (what the model actually sees) ─────────────────────────────

def test_tools_expose_typed_schemas_and_docstrings():
    for t, required in [(search_pdf_knowledge, "query"), (web_search, "query"), (crawl_page, "url")]:
        schema = t.args_schema.model_json_schema()
        assert required in schema["required"]
        assert schema["properties"][required]["description"]
        assert len(t.description) > 80, f"{t.name} needs a real description"


def test_tool_rejects_invalid_input():
    with pytest.raises(Exception):
        search_pdf_knowledge.invoke({"query": "x"})  # shorter than min_length


# ── tools in isolation ──────────────────────────────────────────────────────

def test_pdf_tool_returns_cited_passages_and_records_evidence(vector_store):
    with request_scope(top_k=2) as ctx:
        out = search_pdf_knowledge.invoke({"query": "revenue growth"})
    assert "[AstraDB | report.pdf p.3 | Rank 1]" in out
    assert "Revenue grew 12%" in out
    assert vector_store.queries == [("revenue growth", 2)]  # top_k comes from the request
    assert [d["rank"] for d in ctx.retrieved_docs] == [1, 2]


def test_pdf_tool_deduplicates_repeated_chunks(vector_store):
    with request_scope() as ctx:
        search_pdf_knowledge.invoke({"query": "revenue growth"})
        search_pdf_knowledge.invoke({"query": "revenue again"})
    assert len(ctx.retrieved_docs) == 2


def test_pdf_tool_returns_error_text_instead_of_raising(monkeypatch):
    store = FakeVectorStore(error=RuntimeError("astra down"))
    monkeypatch.setattr("agentflo.tools.pdf_tools.get_vector_store", lambda: store)
    out = search_pdf_knowledge.invoke({"query": "anything"})
    assert out.startswith("Error searching the PDF knowledge base")
    assert "astra down" in out


def test_pdf_tool_reports_no_results(monkeypatch):
    monkeypatch.setattr("agentflo.tools.pdf_tools.get_vector_store", lambda: FakeVectorStore(docs=[]))
    assert "No relevant passages" in search_pdf_knowledge.invoke({"query": "nothing here"})


def test_web_search_lists_candidates_without_fetching(web):
    with request_scope() as ctx:
        out = web_search.invoke({"query": "latest news"})
    assert "1. News A" in out and "https://news.example.com/b" in out
    assert ctx.crawled_pages == []  # searching alone reads no pages


def test_crawl_page_records_page_and_uses_search_snippet(web):
    with request_scope() as ctx:
        web_search.invoke({"query": "latest news"})
        out = crawl_page.invoke({"url": "https://news.example.com/a"})
    assert out.startswith("[Web | Title of a (https://news.example.com/a)]")
    assert ctx.crawled_pages == [
        {"url": "https://news.example.com/a", "title": "Title of a", "snippet": "snippet A"}
    ]
    assert ctx.retrieved_docs[0]["source"] == "Web | Title of a (https://news.example.com/a)"


def test_crawl_budget_is_enforced_and_cached_pages_are_free(web):
    with request_scope(max_web_results=2) as ctx:
        crawl_page.invoke({"url": "https://news.example.com/a"})
        crawl_page.invoke({"url": "https://news.example.com/b"})
        refused = crawl_page.invoke({"url": "https://news.example.com/c"})
        again = crawl_page.invoke({"url": "https://news.example.com/a"})  # cached: free
    assert "Crawl limit reached (2 pages" in refused
    assert again.startswith("[Web | Title of a")
    assert len(ctx.crawled_pages) == 2


def test_failed_fetch_does_not_consume_budget(monkeypatch):
    def boom(url, max_chars=4000):
        raise ConnectionError("timeout")

    monkeypatch.setattr("agentflo.tools.web_tools.fetch_page", boom)
    with request_scope(max_web_results=1) as ctx:
        out = crawl_page.invoke({"url": "https://x.example.com/1"})
        assert "Could not fetch" in out
        assert ctx.reserve_crawl_slot() is True  # the slot was returned


def test_crawl_page_refuses_unsafe_urls_end_to_end(monkeypatch):
    # No fetch_page patch: the real SSRF guard runs.
    for url in ["http://169.254.170.2/v2/credentials", "http://127.0.0.1:8000/health", "file:///etc/passwd"]:
        out = crawl_page.invoke({"url": url})
        assert out.startswith("Refused:"), url


def test_blocked_social_domains_are_not_crawled(web):
    out = crawl_page.invoke({"url": "https://www.youtube.com/watch?v=1"})
    assert "not crawlable" in out


# ── specialists and supervisor ──────────────────────────────────────────────

def test_supervisor_routes_to_pdf_expert_only(vector_store, web):
    supervisor, _ = build_team(
        supervisor_script=[
            ai(tool_calls=[tool_call("ask_pdf_expert", question="What was FY24 revenue growth?")]),
            ai("Revenue grew 12% (report.pdf, p. 3)."),
        ],
        pdf_script=[
            ai(tool_calls=[tool_call("search_pdf_knowledge", query="FY24 revenue growth")]),
            ai("Revenue grew 12% (report.pdf, p. 3)."),
        ],
    )
    result = run_supervisor("What was FY24 revenue growth?", supervisor=supervisor)

    assert result.answer == "Revenue grew 12% (report.pdf, p. 3)."
    assert result.route_decision == "ASTRADB"
    assert result.agents_called == ["pdf_agent"]
    assert len(result.retrieved_docs) == 2 and result.crawled_pages == []


def test_supervisor_routes_to_web_expert_only(vector_store, web):
    supervisor, _ = build_team(
        supervisor_script=[
            ai(tool_calls=[tool_call("ask_web_expert", question="Latest news on topic X?")]),
            ai("Here is the news."),
        ],
        web_script=[
            ai(tool_calls=[tool_call("web_search", query="topic X latest")]),
            ai(tool_calls=[tool_call("crawl_page", url="https://news.example.com/a")]),
            ai("News summary (News A, https://news.example.com/a)."),
        ],
    )
    result = run_supervisor("Latest news on topic X?", supervisor=supervisor)

    assert result.route_decision == "WEB_CRAWL"
    assert result.agents_called == ["web_agent"]
    assert [p["url"] for p in result.crawled_pages] == ["https://news.example.com/a"]
    assert vector_store.queries == []  # the PDF store was never touched


def test_supervisor_runs_both_specialists_in_parallel_and_captures_all_evidence(vector_store, web):
    """The capability the old router could not have: one question, two sources."""
    barrier = threading.Barrier(2, timeout=5)
    seen_threads = set()

    original_pdf = search_pdf_knowledge.func
    original_crawl = crawl_page.func

    def tracked(fn):
        def wrapper(*a, **kw):
            seen_threads.add(threading.get_ident())
            barrier.wait()  # both specialists must be inside a tool at the same moment
            return fn(*a, **kw)
        return wrapper

    search_pdf_knowledge.func = tracked(original_pdf)
    crawl_page.func = tracked(original_crawl)
    try:
        supervisor, _ = build_team(
            supervisor_script=[
                ai(tool_calls=[
                    tool_call("ask_pdf_expert", question="What does our report say about revenue?"),
                    tool_call("ask_web_expert", question="What is the latest industry news on revenue?"),
                ]),
                ai("Report: +12%. News: industry flat."),
            ],
            pdf_script=[
                ai(tool_calls=[tool_call("search_pdf_knowledge", query="revenue")]),
                ai("Report says +12% (report.pdf, p. 3)."),
            ],
            web_script=[
                ai(tool_calls=[tool_call("crawl_page", url="https://news.example.com/a")]),
                ai("Industry flat (News A)."),
            ],
        )
        result = run_supervisor("Compare our report with current news", supervisor=supervisor)
    finally:
        search_pdf_knowledge.func = original_pdf
        crawl_page.func = original_crawl

    assert len(seen_threads) == 2, "specialists did not run concurrently"
    assert result.route_decision == "ASTRADB+WEB_CRAWL"
    assert sorted(result.agents_called) == ["pdf_agent", "web_agent"]
    # evidence recorded from BOTH worker threads reached the caller's context
    assert len(result.retrieved_docs) == 3  # 2 PDF chunks + 1 web page
    assert [d["rank"] for d in result.retrieved_docs] == [1, 2, 3] or sorted(
        d["rank"] for d in result.retrieved_docs
    ) == [1, 2, 3]
    assert len(result.crawled_pages) == 1


def test_supervisor_survives_a_failing_specialist(web):
    supervisor, _ = build_team(
        supervisor_script=[
            ai(tool_calls=[tool_call("ask_pdf_expert", question="Anything in the docs?")]),
            ai(tool_calls=[tool_call("ask_web_expert", question="Anything on the web?")]),
            ai("Final answer from the web."),
        ],
        pdf_script=[ai(tool_calls=[tool_call("no_such_tool", x=1)]), ai("never reached")],
        web_script=[
            ai(tool_calls=[tool_call("crawl_page", url="https://news.example.com/a")]),
            ai("Web says so."),
        ],
    )
    result = run_supervisor("Anything?", supervisor=supervisor)
    assert result.answer == "Final answer from the web."
    assert "web_agent" in result.agents_called


def test_answer_without_calling_any_specialist_is_flagged_by_route_none():
    supervisor, _ = build_team(supervisor_script=[ai("I just made this up.")])
    result = run_supervisor("What is the capital of France?", supervisor=supervisor)
    assert result.route_decision == "NONE" and result.agents_called == []


def test_session_docs_hint_reaches_the_supervisor():
    supervisor, sup_llm = build_team(supervisor_script=[ai("ok")])
    run_supervisor("Tell me about Acme", session_docs=["acme.pdf"], supervisor=supervisor)
    first_call = sup_llm.seen_messages[0]
    human_text = " ".join(str(m.content) for m in first_call if m.type == "human")
    assert "acme.pdf" in human_text and "Tell me about Acme" in human_text


# ── context isolation ───────────────────────────────────────────────────────

def test_concurrent_requests_do_not_share_evidence(vector_store):
    results = {}

    def worker(name, top_k):
        with request_scope(top_k=top_k) as ctx:
            search_pdf_knowledge.invoke({"query": f"query {name}"})
            results[name] = len(ctx.retrieved_docs)

    threads = [threading.Thread(target=worker, args=(n, k)) for n, k in [("a", 1), ("b", 2)]]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results == {"a": 1, "b": 2}


def test_tools_work_outside_a_request(vector_store):
    assert "Revenue grew" in search_pdf_knowledge.invoke({"query": "revenue growth"})
    assert ctxmod._current.get() is None
