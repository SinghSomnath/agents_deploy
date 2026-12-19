"""
Entry point the API calls to answer a question with the supervisor.

`run_supervisor` is synchronous and blocking (it makes several LLM calls), so
FastAPI endpoints must call it through `run_in_threadpool`; otherwise it would
block the event loop and the ALB's /health checks with it.
"""

import logging
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional, Sequence

from agentflo.agents.factory import message_text
from agentflo.agents.supervisor import build_supervisor
from agentflo.context import request_scope
from agentflo.services import get_llm
from agentflo.settings import get_supervisor_recursion_limit

logger = logging.getLogger(__name__)


@dataclass
class AgentRunResult:
    answer: str
    route_decision: str
    agents_called: list[str] = field(default_factory=list)
    retrieved_docs: list[dict] = field(default_factory=list)
    crawled_pages: list[dict] = field(default_factory=list)


@lru_cache(maxsize=1)
def get_supervisor():
    """The production supervisor, built once on first use."""
    return build_supervisor(get_llm())


def _build_prompt(question: str, session_docs: Sequence[str]) -> str:
    """
    The original router told the model which PDFs were ingested. Keep that
    hint, but only claim what is known: the registry is per-process memory,
    while AstraDB persists, so "no uploads yet" would be misleading.
    """
    if not session_docs:
        return question
    shown = ", ".join(session_docs[:5]) + ("..." if len(session_docs) > 5 else "")
    return (
        f"Note: {len(session_docs)} PDF(s) were uploaded in this session ({shown}); the "
        "knowledge base may hold more from earlier sessions.\n\n"
        f"Question: {question}"
    )


def run_supervisor(
    question: str,
    *,
    top_k: int = 4,
    max_web_results: int = 5,
    session_docs: Sequence[str] = (),
    supervisor: Optional[object] = None,
) -> AgentRunResult:
    """Answer `question` with the supervisor and return the answer plus its evidence."""
    agent = supervisor if supervisor is not None else get_supervisor()

    with request_scope(top_k=top_k, max_web_results=max_web_results) as ctx:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": _build_prompt(question, session_docs)}]},
            config={"recursion_limit": get_supervisor_recursion_limit()},
        )
        answer = message_text(result["messages"][-1])

        logger.info(
            "Supervisor finished: route=%s agents=%s chunks=%d pages=%d",
            ctx.route_decision(), ctx.agents_called,
            len(ctx.retrieved_docs), len(ctx.crawled_pages),
        )
        return AgentRunResult(
            answer=answer,
            route_decision=ctx.route_decision(),
            agents_called=list(ctx.agents_called),
            retrieved_docs=list(ctx.retrieved_docs),
            crawled_pages=list(ctx.crawled_pages),
        )
