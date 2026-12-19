"""
PDF agent — answers questions from the user's uploaded documents (AstraDB).

One job, one tool. Nothing here knows about the web or about other agents.
"""

from agentflo.agents.factory import create_agent
from agentflo.settings import PDF_AGENT_NAME
from agentflo.tools.pdf_tools import search_pdf_knowledge

PDF_AGENT_PROMPT = (
    "You are the PDF specialist. Your only source of knowledge is the user's uploaded "
    "PDF documents, which you reach through the search_pdf_knowledge tool.\n\n"
    "Rules:\n"
    "- Always call search_pdf_knowledge before answering. If the first results are weak, "
    "search again with different wording (at most 3 searches).\n"
    "- Answer using only the retrieved passages. Never use outside knowledge.\n"
    "- Cite the filename and page number for every claim, e.g. (report.pdf, p. 4).\n"
    "- If the passages do not fully answer the question, say so explicitly and state "
    "what is missing.\n"
    "- Be concise but complete."
)


def build_pdf_agent(llm):
    """Build the PDF specialist around the given chat model."""
    return create_agent(
        model=llm,
        tools=[search_pdf_knowledge],
        system_prompt=PDF_AGENT_PROMPT,
        name=PDF_AGENT_NAME,
    )
