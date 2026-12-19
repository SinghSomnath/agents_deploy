"""
PDF knowledge tool — the AstraDB retrieval step of the original graph,
exposed as a typed tool.

The docstring is the model's only documentation for the tool, so it says
what the tool searches, what it returns, and when NOT to use it.
"""

import logging

from langchain.tools import tool
from pydantic import BaseModel, Field

from agentflo.context import get_request_context
from agentflo.services import get_vector_store

logger = logging.getLogger(__name__)


class PdfSearchInput(BaseModel):
    query: str = Field(
        ...,
        min_length=2,
        max_length=500,
        description=(
            "A focused natural-language search query, e.g. 'termination clause notice period'. "
            "Include the key names or terms from the user's question."
        ),
    )


@tool("search_pdf_knowledge", args_schema=PdfSearchInput)
def search_pdf_knowledge(query: str) -> str:
    """Search the user's uploaded PDF documents (company docs, manuals, research papers,
    internal reports) using semantic vector search.

    Returns the most relevant passages. Each passage starts with a header like
    "[AstraDB | report.pdf p.4 | Rank 1]" giving the filename and page, so you can cite it.
    Returns a message saying so if nothing relevant is found.

    Use this for questions that may be answered by the uploaded documents. Do NOT use it
    for current events or general public information; the PDFs will not contain those.
    """
    ctx = get_request_context()
    try:
        results = get_vector_store().similarity_search(query=query, k=ctx.top_k)
    except Exception as exc:  # return the error so the agent can react instead of crashing
        logger.error("AstraDB retrieval error: %s", exc)
        return f"Error searching the PDF knowledge base: {exc}"

    logger.info("Retrieved %d chunks from AstraDB for query: '%s'", len(results), query)
    if not results:
        return "No relevant passages were found in the uploaded PDFs for this query."

    records = ctx.add_pdf_chunks(results)
    return "\n---\n".join(
        f"[{rec['source']} | Rank {rec['rank']}]\n{rec['content']}" for rec in records
    )
