"""
API-level tests for /ask and /health through FastAPI, with the real supervisor
wiring and scripted LLMs. `config` is stubbed in conftest.py, so importing the
main script touches no external service.
"""

import asyncio
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import langgraph_pdf_webcrawl_router_agent as main
from agentflo.agents.pdf_agent import build_pdf_agent
from agentflo.agents.supervisor import build_supervisor, default_experts
from agentflo.agents.web_agent import build_web_agent
from agentflo.runner import AgentRunResult
from agentflo.settings import get_llm_model
from fakes import FakeDoc, FakeVectorStore, ScriptedChatModel, ai, tool_call

client = TestClient(main.app)


def supervisor_with(sup_script, pdf_script=None, web_script=None):
    sup_llm = ScriptedChatModel(script=sup_script)
    experts = default_experts(sup_llm)
    experts[0].agent = build_pdf_agent(ScriptedChatModel(script=pdf_script or [ai("pdf")]))
    experts[1].agent = build_web_agent(ScriptedChatModel(script=web_script or [ai("web")]))
    return build_supervisor(sup_llm, experts)


class FakeRouterGraph:
    """Stands in for the legacy compiled graph."""

    def __init__(self, route="WEB_CRAWL", answer="router answer"):
        self.route, self.answer, self.calls = route, answer, []

    def invoke(self, state):
        self.calls.append(state)
        return {
            "messages": [AIMessage(content=self.answer)],
            "route_decision": self.route,
            "retrieved_docs": [{"rank": 1, "source": "Web | T (https://x.example.com)",
                                "content": "c", "metadata": {"url": "https://x.example.com"}}],
            "crawled_pages": [{"url": "https://x.example.com", "title": "T", "snippet": "s"}],
        }


@pytest.fixture(autouse=True)
def default_mode(monkeypatch):
    monkeypatch.delenv("AGENT_MODE", raising=False)


# ── supervisor mode ─────────────────────────────────────────────────────────

def test_ask_supervisor_mode_end_to_end(monkeypatch):
    store = FakeVectorStore(docs=[FakeDoc("Revenue grew 12%.", source="r.pdf", page=3, chunk=1, file_sha256="h")])
    monkeypatch.setattr("agentflo.tools.pdf_tools.get_vector_store", lambda: store)
    sup = supervisor_with(
        [ai(tool_calls=[tool_call("ask_pdf_expert", question="Revenue growth?")]), ai("Grew 12% (r.pdf, p. 3).")],
        pdf_script=[ai(tool_calls=[tool_call("search_pdf_knowledge", query="revenue")]), ai("12%")],
    )
    monkeypatch.setattr("agentflo.runner.get_supervisor", lambda: sup)

    resp = client.post("/ask", json={"question": "Revenue growth?", "top_k": 1})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["agent_mode"] == "supervisor"
    assert body["route_decision"] == "ASTRADB"
    assert body["agents_called"] == ["pdf_agent"]
    assert body["answer"] == "Grew 12% (r.pdf, p. 3)."
    assert len(body["retrieved_documents"]) == 1  # top_k from the request was honoured
    assert body["retrieved_documents"][0]["source"] == "AstraDB | r.pdf p.3"
    assert body["crawled_pages"] == []


def test_ask_both_specialists_reports_combined_route(monkeypatch):
    monkeypatch.setattr("agentflo.tools.pdf_tools.get_vector_store",
                        lambda: FakeVectorStore(docs=[FakeDoc("doc", source="r.pdf", page=1, chunk=1, file_sha256="h")]))
    monkeypatch.setattr("agentflo.tools.web_tools.fetch_page",
                        lambda url, max_chars=4000: {"url": url, "title": "News", "content": "text"})
    sup = supervisor_with(
        [ai(tool_calls=[tool_call("ask_pdf_expert", question="What does the report say?"), tool_call("ask_web_expert", question="What is the latest news?")]),
         ai("Combined.")],
        pdf_script=[ai(tool_calls=[tool_call("search_pdf_knowledge", query="report")]), ai("pdf")],
        web_script=[ai(tool_calls=[tool_call("crawl_page", url="https://news.example.com/a")]), ai("web")],
    )
    monkeypatch.setattr("agentflo.runner.get_supervisor", lambda: sup)

    body = client.post("/ask", json={"question": "Compare our report with current news"}).json()
    assert body["route_decision"] == "ASTRADB+WEB_CRAWL"
    assert sorted(body["agents_called"]) == ["pdf_agent", "web_agent"]
    assert len(body["retrieved_documents"]) == 2 and len(body["crawled_pages"]) == 1


def test_supervisor_with_no_specialist_falls_back_to_router(monkeypatch):
    monkeypatch.setattr("agentflo.runner.get_supervisor", lambda: supervisor_with([ai("made up")]))
    router = FakeRouterGraph(answer="grounded router answer")
    monkeypatch.setattr(main, "AGENT", router)

    body = client.post("/ask", json={"question": "What is the capital of France?"}).json()
    assert body["agent_mode"] == "router_fallback"
    assert body["answer"] == "grounded router answer"
    assert body["agents_called"] == []
    assert len(router.calls) == 1


def test_supervisor_exception_returns_500(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("llm down")
    monkeypatch.setattr(main, "run_supervisor", boom)
    resp = client.post("/ask", json={"question": "anything"})
    assert resp.status_code == 500 and "llm down" in resp.json()["detail"]


# ── router mode (the original behaviour, unchanged) ─────────────────────────

def test_per_request_mode_router(monkeypatch):
    router = FakeRouterGraph(route="ASTRADB")
    monkeypatch.setattr(main, "AGENT", router)
    monkeypatch.setattr(main, "run_supervisor", lambda *a, **k: pytest.fail("supervisor must not run"))

    body = client.post("/ask", json={"question": "hello there", "mode": "router", "top_k": 3,
                                     "max_web_results": 2}).json()
    assert body["agent_mode"] == "router" and body["route_decision"] == "ASTRADB"
    assert body["agents_called"] == []
    assert router.calls[0]["top_k"] == 3 and router.calls[0]["max_web_results"] == 2


def test_env_var_selects_router_mode(monkeypatch):
    monkeypatch.setenv("AGENT_MODE", "router")
    router = FakeRouterGraph()
    monkeypatch.setattr(main, "AGENT", router)
    monkeypatch.setattr(main, "run_supervisor", lambda *a, **k: pytest.fail("supervisor must not run"))
    body = client.post("/ask", json={"question": "hello there"}).json()
    assert body["agent_mode"] == "router"


def test_response_schema_is_backward_compatible(monkeypatch):
    monkeypatch.setattr(main, "AGENT", FakeRouterGraph())
    body = client.post("/ask", json={"question": "hello there", "mode": "router"}).json()
    for key in ["question", "route_decision", "answer", "retrieved_documents", "crawled_pages", "duration_seconds"]:
        assert key in body  # everything the old frontend reads is still there


def test_invalid_mode_is_rejected():
    assert client.post("/ask", json={"question": "hello there", "mode": "chaos"}).status_code == 422


# ── health ──────────────────────────────────────────────────────────────────

def test_health_reports_mode_and_model():
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["agent_mode"] == "supervisor"
    assert body["llm_model"] == get_llm_model()


# ── the event loop must stay free while the agent works ─────────────────────

def test_health_stays_responsive_during_a_slow_ask(monkeypatch):
    """
    The ALB health check hits /health. If /ask blocked the event loop for the
    duration of a multi-LLM-call run, /health would stall and the task could be
    marked unhealthy and killed mid-request.
    """
    def slow_supervisor(*a, **k):
        time.sleep(1.5)
        return AgentRunResult(answer="done", route_decision="ASTRADB", agents_called=["pdf_agent"])

    monkeypatch.setattr(main, "run_supervisor", slow_supervisor)

    async def scenario():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            ask = asyncio.create_task(c.post("/ask", json={"question": "slow question"}))
            await asyncio.sleep(0.2)  # let /ask get going
            t0 = time.perf_counter()
            health = await c.get("/health")
            health_latency = time.perf_counter() - t0
            ask_resp = await ask
            return health.status_code, health_latency, ask_resp.status_code

    health_status, health_latency, ask_status = asyncio.run(scenario())
    assert (health_status, ask_status) == (200, 200)
    assert health_latency < 0.5, f"/health took {health_latency:.2f}s while /ask was running"
