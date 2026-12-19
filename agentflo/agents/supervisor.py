"""
Supervisor — coordinates the specialist agents by calling them as tools.

This is the "subagents" pattern recommended by LangChain (the old
langgraph-supervisor package is no longer maintained): each specialist is
wrapped in a tool, and a main agent decides which to call, with what
question, and how to combine the answers. Because they are just tools, the
supervisor can call several in one turn and they run in parallel.

Adding a specialist (a fact-checker, say) is three steps: write its module
like pdf_agent.py, wrap it in an `Expert`, and add it to `default_experts`.
"""

import logging
from dataclasses import dataclass
from typing import Any, Sequence

from langchain.tools import tool
from pydantic import BaseModel, Field

from agentflo.agents.factory import create_agent, message_text
from agentflo.agents.pdf_agent import build_pdf_agent
from agentflo.agents.web_agent import build_web_agent
from agentflo.context import get_request_context
from agentflo.settings import PDF_AGENT_NAME, WEB_AGENT_NAME, get_subagent_recursion_limit

logger = logging.getLogger(__name__)

SUPERVISOR_PROMPT = (
    "You coordinate a small team of specialist agents. You never answer factual questions "
    "from your own knowledge: you delegate to the specialists, then combine what they "
    "return.\n\n"
    "Specialists (available as tools):\n"
    "- ask_pdf_expert: the user's uploaded PDF documents (company docs, technical manuals, "
    "research papers, internal reports).\n"
    "- ask_web_expert: live public web information (recent news, public facts, product "
    "info, anything unlikely to be in the uploaded documents).\n\n"
    "Rules:\n"
    "1. Always consult at least one specialist before answering a factual question.\n"
    "2. Documents first: if the question contains a proper noun, name or specific term "
    "that could appear in the uploaded documents, or is a single word or name, ask the PDF "
    "expert. Use the web expert for clearly time-sensitive questions (latest, recent, "
    "current news) or general public information.\n"
    "3. If the question needs both (for example comparing an uploaded report with current "
    "news), call both experts in the same turn so they run in parallel.\n"
    "4. If one expert finds nothing relevant and the other could help, ask the other.\n"
    "5. Experts cannot see the conversation: give each a complete, self-contained question.\n"
    "6. Write the final answer using only what the experts returned. Keep their citations "
    "(filename and page, or page title and URL). State clearly when information is "
    "missing or sources disagree.\n"
    "7. Be concise but complete. Do not mention the experts or tools in your answer."
)


class ExpertQuestion(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="A complete, self-contained question. The expert cannot see the chat.",
    )


@dataclass
class Expert:
    """A specialist agent plus how the supervisor sees it."""

    tool_name: str
    description: str
    agent_name: str
    agent: Any


def _delegate(expert: Expert, question: str) -> str:
    """Run one specialist and return its final answer as text."""
    get_request_context().record_agent_call(expert.agent_name)
    logger.info("Supervisor -> %s: %s", expert.agent_name, question)
    try:
        result = expert.agent.invoke(
            {"messages": [{"role": "user", "content": question}]},
            config={"recursion_limit": get_subagent_recursion_limit()},
        )
    except Exception as exc:  # keep the supervisor alive; it can try the other expert
        logger.error("%s failed: %s", expert.agent_name, exc)
        return f"The {expert.agent_name} failed to answer: {exc}"
    return message_text(result["messages"][-1])


def make_expert_tool(expert: Expert):
    """Wrap a specialist agent as a tool the supervisor can call."""

    @tool(expert.tool_name, args_schema=ExpertQuestion, description=expert.description)
    def _expert_tool(question: str) -> str:
        return _delegate(expert, question)

    return _expert_tool


def default_experts(llm) -> list[Expert]:
    return [
        Expert(
            tool_name="ask_pdf_expert",
            description=(
                "Ask the PDF specialist a question about the user's uploaded documents "
                "(company docs, manuals, research papers, internal reports). Returns an "
                "answer grounded in the documents with filename and page citations."
            ),
            agent_name=PDF_AGENT_NAME,
            agent=build_pdf_agent(llm),
        ),
        Expert(
            tool_name="ask_web_expert",
            description=(
                "Ask the web research specialist a question that needs current or public "
                "information (recent news, public facts, product info). Returns an answer "
                "grounded in live web pages with title and URL citations."
            ),
            agent_name=WEB_AGENT_NAME,
            agent=build_web_agent(llm),
        ),
    ]


def build_supervisor(llm, experts: Sequence[Expert] | None = None):
    """Build the supervisor agent. Pass `experts` to override the default team."""
    team = list(experts) if experts is not None else default_experts(llm)
    return create_agent(
        model=llm,
        tools=[make_expert_tool(e) for e in team],
        system_prompt=SUPERVISOR_PROMPT,
        name="supervisor",
    )
