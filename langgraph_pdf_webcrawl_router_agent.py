"""
LangGraph PDF + Web Assistant — multi-agent supervisor (with the original router kept)
FastAPI-powered REST API with PDF ingestion into AstraDB and live web crawling.

Python Version: 3.13.1

How /ask answers a question (AGENT_MODE):
    supervisor (default)  A supervisor agent calls two specialist agents as tools:
                            - pdf_agent : search_pdf_knowledge   (AstraDB)
                            - web_agent : web_search + crawl_page (DuckDuckGo + page reader)
                          The supervisor decides which to call, and can call both in
                          parallel for questions that need documents AND current news.
    router                The original graph: one LLM call picks ASTRADB or WEB_CRAWL,
                          then a fixed retrieve -> generate pipeline runs.
    Override per request with {"mode": "router"} in the /ask body, which makes it easy
    to compare the two on the same question. If the supervisor answers without
    consulting any specialist, the request falls back to the router automatically.

Required .env variables:
    OPENROUTER_API_KEY (or OPENAI_API_KEY)  – LLM & embedding credentials
    ASTRA_DB_API_ENDPOINT                   – AstraDB Data API endpoint
    ASTRA_DB_APPLICATION_TOKEN              – AstraDB application token
    ASTRA_DB_COLLECTION                     – (optional, default: "default_collection")
    ASTRA_DB_KEYSPACE                       – (optional, default: "default_keyspace")
    AGENT_MODE                              – (optional, "supervisor" | "router", default: supervisor)
    AGENT_LLM_MODEL                         – (optional, default: "qwen/qwen3.7-plus")
    SUPERVISOR_RECURSION_LIMIT              – (optional, default: 12) max steps for the supervisor
    SUBAGENT_RECURSION_LIMIT                – (optional, default: 10) max steps per specialist

Install dependencies:
    pip install fastapi uvicorn pypdf langchain-text-splitters \
                duckduckgo-search beautifulsoup4 requests lxml \
                "langchain>=1.0" "langgraph>=1.0"

Run with:
    uvicorn langgraph_pdf_webcrawl_router_agent:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
    POST /upload     - Upload a PDF and store its chunks into AstraDB
    POST /ask        - Submit a question (answered by the supervisor or the router)
    GET  /documents  - List all ingested PDF documents tracked in memory
    GET  /health     - Health check
    GET  /docs       - Auto-generated Swagger UI

Code layout:
    agentflo/tools/   typed @tool functions (search_pdf_knowledge, web_search, crawl_page)
    agentflo/agents/  pdf_agent, web_agent, supervisor — one module each
    agentflo/runner.py   run_supervisor(), the entry point /ask calls
    agentflo/web_utils.py  SSRF-safe fetching, HTML cleaning, DuckDuckGo search
"""
from typing import Annotated, Literal, Optional
from typing_extensions import TypedDict

from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import io
import os
import time
import hashlib
import logging
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from pypdf import PdfReader

# config must be imported before agentflo: it loads AWS Secrets Manager / .env
# values into os.environ, which agentflo reads lazily.
from config import (
    openrouter_model,
    openrouter_model_dimensions,
)

from agentflo.runner import run_supervisor
from agentflo.services import get_embeddings, get_llm, get_vector_store
from agentflo.settings import (
    WEB_SEARCH_MAX_RESULTS,
    get_agent_mode,
    get_llm_model,
)
from agentflo.web_utils import search_and_crawl


# ============================================================================
# LOGGING
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================================
# CONSTANTS
# ============================================================================
# The crawl constants (WEB_SEARCH_MAX_RESULTS, WEB_PAGE_MAX_CHARS, HTTP_TIMEOUT,
# CRAWL_USER_AGENT, BLOCKED_DOMAINS) now live in agentflo/settings.py so the
# tools and this script share one definition. Imported at the top of this file.


# ============================================================================
# FASTAPI APP
# ============================================================================

app = FastAPI(
    title="LangGraph PDF + Web Assistant API",
    description=(
        "Upload PDFs into AstraDB and ask questions. A supervisor agent consults "
        "a PDF specialist (your uploaded documents) and a web specialist (live "
        "pages), in parallel when a question needs both. The original single-"
        "router pipeline is still available via AGENT_MODE=router."
    ),
    version="4.0.0",
)


# ============================================================================
# IN-MEMORY DOCUMENT REGISTRY
# ============================================================================

INGESTED_DOCS: dict[str, dict] = {}   # sha256 -> metadata dict


# ============================================================================
# REQUEST / RESPONSE SCHEMAS
# ============================================================================

class UploadResponse(BaseModel):
    filename: str
    file_sha256: str
    total_pages: int
    total_chunks: int
    chunk_size: int
    chunk_overlap: int
    collection: str
    ingested_at: str
    already_existed: bool = Field(
        description="True if this exact file was already ingested previously."
    )


class DocumentRecord(BaseModel):
    filename: str
    file_sha256: str
    total_pages: int
    total_chunks: int
    ingested_at: str


class DocumentListResponse(BaseModel):
    total: int
    documents: list[DocumentRecord]


class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="The question you want the agent to answer.",
        examples=["What are the latest advancements in quantum computing?"],
    )
    top_k: Optional[int] = Field(
        default=4,
        ge=1,
        le=10,
        description="Number of chunks to retrieve from AstraDB (ignored for web crawl).",
    )
    max_web_results: Optional[int] = Field(
        default=WEB_SEARCH_MAX_RESULTS,
        ge=1,
        le=10,
        description="Max web pages to read per question (enforced as a budget on the crawl tool).",
    )
    mode: Optional[Literal["supervisor", "router"]] = Field(
        default=None,
        description=(
            "Override AGENT_MODE for this request: 'supervisor' (multi-agent) or 'router' "
            "(original single-router graph). Useful for comparing answers."
        ),
    )


class CrawledPage(BaseModel):
    url: str
    title: str
    snippet: str


class RetrievedDocument(BaseModel):
    rank: int
    source: str
    content: str
    metadata: dict


class QuestionResponse(BaseModel):
    question: str
    route_decision: str = Field(
        description=(
            "Which sources were used: ASTRADB, WEB_CRAWL, or ASTRADB+WEB_CRAWL when the "
            "supervisor consulted both. (The router mode only ever returns one of the first two.)"
        )
    )
    answer: str
    retrieved_documents: list[RetrievedDocument]
    crawled_pages: list[CrawledPage] = Field(
        default_factory=list,
        description="Web pages read while answering (empty when only PDFs were used).",
    )
    duration_seconds: float
    agent_mode: str = Field(
        default="router",
        description="'supervisor', 'router', or 'router_fallback' (supervisor consulted no specialist).",
    )
    agents_called: list[str] = Field(
        default_factory=list,
        description="Specialist agents the supervisor consulted, e.g. ['pdf_agent', 'web_agent'].",
    )


class HealthResponse(BaseModel):
    status: str
    llm_model: str
    embedding_model: str
    astradb_collection: str
    ingested_documents: int
    agent_mode: str = "supervisor"


# ============================================================================
# STATE DEFINITION
# ============================================================================

class State(TypedDict):
    messages: Annotated[list, add_messages]
    route_decision: str          # "ASTRADB" | "WEB_CRAWL"
    retrieved_docs: list         # unified doc list for response generator
    crawled_pages: list          # [{url, title, snippet}] — web-crawl metadata
    top_k: int
    max_web_results: int


# ============================================================================
# SHARED SERVICES (via config.py)
# ============================================================================

# Created once here so a bad credential or unreachable AstraDB fails at startup
# (as before). The tools and agents obtain the very same instances through
# agentflo.services, so everything shares one LLM client and one vector store.
llm = get_llm()
embeddings = get_embeddings()
astra_vector_store = get_vector_store()


# ============================================================================
# PDF INGESTION HELPERS
# ============================================================================

def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_text_from_pdf(raw_bytes: bytes) -> tuple[list[tuple[int, str]], int]:
    reader = PdfReader(io.BytesIO(raw_bytes))
    pages: list[tuple[int, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((i, text))
    return pages, len(reader.pages)


def chunk_pages(
    pages: list[tuple[int, str]],
    filename: str,
    file_sha256: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )
    documents: list[Document] = []
    for page_num, page_text in pages:
        chunks = splitter.split_text(page_text)
        for chunk_idx, chunk in enumerate(chunks, start=1):
            documents.append(Document(
                page_content=chunk,
                metadata={
                    "source": filename,
                    "file_sha256": file_sha256,
                    "page": page_num,
                    "chunk": chunk_idx,
                    "total_chunks_on_page": len(chunks),
                },
            ))
    return documents


# ============================================================================
# WEB CRAWL HELPERS
# ============================================================================
# _is_blocked, _clean_html, _page_title and search_and_crawl moved to
# agentflo/web_utils.py (now SSRF-safe) so the legacy router graph below and the
# new web tools share one implementation. search_and_crawl is imported at the top.


# ============================================================================
# GRAPH NODES
# ============================================================================

def router_node(state: State) -> State:
    """Routes the question to either AstraDB or the web crawler."""
    user_question = state["messages"][0].content

    has_custom_docs = len(INGESTED_DOCS) > 0

    doc_files = [doc["filename"] for doc in INGESTED_DOCS.values()] if has_custom_docs else []
    doc_list = (
        ", ".join(doc_files[:5]) + ("..." if len(doc_files) > 5 else "")
        if doc_files
        else "none"
    )

    doc_hint = (
        f"Note: AstraDB currently holds {len(INGESTED_DOCS)} ingested PDF document(s): {doc_list}. "
        "Prefer ASTRADB for questions that are likely answered by those files."
        if has_custom_docs
        else "Note: no PDFs have been uploaded yet — prefer WEB_CRAWL unless the question "
             "is clearly domain-specific."
    )

    routing_prompt = (
        "You are a routing assistant. Decide whether the question below should be "
        "answered using:\n\n"
        "1. **ASTRADB** – a vector database containing domain-specific PDF documents "
        "(company docs, technical manuals, research papers, internal reports, etc.)\n"
        "2. **WEB_CRAWL** – live web search and page crawling for current or general "
        "information (recent news, public facts, product info, anything not in the "
        "uploaded docs)\n\n"
        f"{doc_hint}\n\n"
        "Important routing rules:\n"
        "- If the question contains a proper noun, name, or specific term that could "
        "be in the uploaded documents, choose ASTRADB\n"
        "- For single-word queries or names, prefer ASTRADB if documents exist\n"
        "- Only choose WEB_CRAWL for clearly time-sensitive queries (latest, recent, "
        "current news) or general web information\n\n"
        f"Question: {user_question}\n\n"
        'Respond with ONLY one of these two words: "ASTRADB" or "WEB_CRAWL".'
    )

    system_msg = (
        "You are a routing decision maker. When documents exist in AstraDB, favor "
        "routing there unless the question explicitly asks for current/latest "
        "information from the web. Single words or names should go to ASTRADB first. "
        "Respond with only 'ASTRADB' or 'WEB_CRAWL'."
    )

    response = llm.invoke([
        SystemMessage(content=system_msg),
        HumanMessage(content=routing_prompt),
    ])
    route_decision = response.content.strip().upper()

    if route_decision not in ("ASTRADB", "WEB_CRAWL"):
        route_decision = "WEB_CRAWL"

    logger.info("Routing decision: %s", route_decision)
    return {
        "route_decision": route_decision,
        "messages": [AIMessage(content=f"Routing to {route_decision}...")],
    }


def astradb_retrieval_node(state: State) -> State:
    """Retrieves relevant chunks from AstraDB."""
    user_question = state["messages"][0].content
    top_k = state.get("top_k", 4)

    logger.info("Searching AstraDB — query: '%s'  top_k: %d", user_question, top_k)

    try:
        results = astra_vector_store.similarity_search(query=user_question, k=top_k)

        retrieved_docs = [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "source": (
                    f"AstraDB | {doc.metadata.get('source', 'unknown')} "
                    f"p.{doc.metadata.get('page', '?')}"
                ),
                "rank": idx,
            }
            for idx, doc in enumerate(results, 1)
        ]

        logger.info("Retrieved %d chunks from AstraDB", len(retrieved_docs))
        return {
            "retrieved_docs": retrieved_docs,
            "crawled_pages": [],
            "messages": [AIMessage(content=f"Retrieved {len(retrieved_docs)} chunks from AstraDB")],
        }

    except Exception as exc:
        logger.error("AstraDB retrieval error: %s", exc)
        return {
            "retrieved_docs": [],
            "crawled_pages": [],
            "messages": [AIMessage(content=f"Error retrieving from AstraDB: {exc}")],
        }


def web_crawl_retrieval_node(state: State) -> State:
    """
    Runs a DuckDuckGo search, crawls the top result pages, and
    returns their cleaned text as retrieved documents.
    """
    user_question = state["messages"][0].content
    max_results = state.get("max_web_results", WEB_SEARCH_MAX_RESULTS)

    logger.info("Starting web crawl for: %s  (max_results=%d)", user_question, max_results)

    crawled = search_and_crawl(user_question, max_results=max_results)

    if not crawled:
        logger.warning("Web crawl returned no results for: %s", user_question)
        return {
            "retrieved_docs": [],
            "crawled_pages": [],
            "messages": [AIMessage(content="Web crawl returned no usable results.")],
        }

    retrieved_docs = [
        {
            "content": page["content"],
            "metadata": {"url": page["url"], "title": page["title"]},
            "source": f"Web | {page['title']} ({page['url']})",
            "rank": idx,
        }
        for idx, page in enumerate(crawled, 1)
    ]

    crawled_pages_meta = [
        {"url": p["url"], "title": p["title"], "snippet": p["snippet"]}
        for p in crawled
    ]

    return {
        "retrieved_docs": retrieved_docs,
        "crawled_pages": crawled_pages_meta,
        "messages": [AIMessage(content=f"Crawled {len(crawled)} web pages")],
    }


def response_generator_node(state: State) -> State:
    """Generates the final answer from retrieved context."""
    user_question = state["messages"][0].content
    retrieved_docs = state["retrieved_docs"]
    route_decision = state.get("route_decision", "")

    if not retrieved_docs:
        hint = (
            "Try uploading a PDF via /upload."
            if route_decision == "ASTRADB"
            else "The web crawl did not return usable content — try rephrasing."
        )
        return {
            "messages": [
                AIMessage(content=(
                    f"I couldn't retrieve any relevant information for your question. {hint}"
                ))
            ]
        }

    context = "\n---\n".join(
        f"[{doc['source']} | Rank {doc['rank']}]\n{doc['content']}"
        for doc in retrieved_docs
    )

    source_instruction = (
        "Cite the filename and page number when referencing AstraDB content."
        if route_decision == "ASTRADB"
        else "Cite the page title and URL when referencing web content."
    )

    response_prompt = (
        "Answer the user's question using only the retrieved information below.\n\n"
        f"User Question: {user_question}\n\n"
        f"Retrieved Information:\n{context}\n\n"
        "Instructions:\n"
        "- Give a clear, accurate answer grounded in the retrieved information.\n"
        f"- {source_instruction}\n"
        "- If the content doesn't fully answer the question, say so explicitly.\n"
        "- Be concise but complete.\n\n"
        "Answer:"
    )

    response = llm.invoke([
        SystemMessage(
            content="You are a helpful assistant that answers questions from retrieved sources."
        ),
        HumanMessage(content=response_prompt),
    ])
    logger.info("Final response generated")
    return {"messages": [AIMessage(content=response.content)]}


# ============================================================================
# CONDITIONAL EDGE
# ============================================================================

def route_to_retrieval(state: State) -> Literal["astradb_retrieval", "web_crawl_retrieval"]:
    if state.get("route_decision") == "ASTRADB":
        return "astradb_retrieval"
    return "web_crawl_retrieval"


# ============================================================================
# GRAPH BUILDER
# ============================================================================

def build_graph():
    """
    Constructs the LangGraph routing agent.

    Flow:
      router → (conditional) → astradb_retrieval / web_crawl_retrieval
             → response_generator → END
    """
    graph = StateGraph(State)

    graph.add_node("router", router_node)
    graph.add_node("astradb_retrieval", astradb_retrieval_node)
    graph.add_node("web_crawl_retrieval", web_crawl_retrieval_node)
    graph.add_node("response_generator", response_generator_node)

    graph.set_entry_point("router")

    graph.add_conditional_edges(
        "router",
        route_to_retrieval,
        {
            "astradb_retrieval": "astradb_retrieval",
            "web_crawl_retrieval": "web_crawl_retrieval",
        },
    )

    graph.add_edge("astradb_retrieval", "response_generator")
    graph.add_edge("web_crawl_retrieval", "response_generator")
    graph.add_edge("response_generator", "__end__")

    return graph.compile()


AGENT = build_graph()


# ============================================================================
# FASTAPI ENDPOINTS
# ============================================================================

@app.post(
    "/upload",
    response_model=UploadResponse,
    tags=["Ingestion"],
    summary="Upload a PDF and store its chunks into AstraDB",
)
async def upload_pdf(
    file: UploadFile = File(..., description="PDF file to ingest"),
    chunk_size: int = Form(
        default=1000, ge=100, le=5000,
        description="Max characters per chunk (default 1000)",
    ),
    chunk_overlap: int = Form(
        default=200, ge=0, le=1000,
        description="Character overlap between consecutive chunks (default 200)",
    ),
):
    """
    Upload a **PDF file**. The endpoint will:

    1. Validate the file is a PDF.
    2. Compute a **SHA-256 fingerprint** to skip duplicate uploads.
    3. Extract text page-by-page with **pypdf**.
    4. Split into overlapping chunks with **RecursiveCharacterTextSplitter**.
    5. Embed and store every chunk in **AstraDB** with source + page metadata.
    """
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. Please upload a PDF.",
        )
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="File must have a .pdf extension.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    file_hash = _sha256(raw_bytes)
    logger.info("Received '%s'  size=%d bytes  sha256=%s", file.filename, len(raw_bytes), file_hash)

    if file_hash in INGESTED_DOCS:
        existing = INGESTED_DOCS[file_hash]
        logger.info("Duplicate upload — skipping ingestion for '%s'", file.filename)
        return UploadResponse(
            **existing,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            collection=os.getenv("ASTRA_DB_COLLECTION", "default_collection"),
            already_existed=True,
        )

    try:
        pages, total_pages = extract_text_from_pdf(raw_bytes)
    except Exception as exc:
        logger.error("PDF parsing error: %s", exc)
        raise HTTPException(status_code=422, detail=f"Could not parse PDF: {exc}")

    if not pages:
        raise HTTPException(
            status_code=422,
            detail=(
                "No extractable text found in the PDF. "
                "It may be a scanned image — please use an OCR-processed PDF."
            ),
        )

    logger.info("Extracted text from %d/%d pages", len(pages), total_pages)

    documents = chunk_pages(
        pages=pages,
        filename=file.filename,
        file_sha256=file_hash,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    logger.info("Created %d chunks", len(documents))

    try:
        astra_vector_store.add_documents(documents)
        logger.info(
            "Stored %d chunks into AstraDB collection '%s'",
            len(documents),
            os.getenv("ASTRA_DB_COLLECTION", "default_collection"),
        )
    except Exception as exc:
        logger.error("AstraDB write error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Failed to store chunks in AstraDB: {exc}")

    record = {
        "filename": file.filename,
        "file_sha256": file_hash,
        "total_pages": total_pages,
        "total_chunks": len(documents),
        "ingested_at": datetime.now(timezone.utc).isoformat(),
    }
    INGESTED_DOCS[file_hash] = record

    return UploadResponse(
        **record,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        collection=os.getenv("ASTRA_DB_COLLECTION", "default_collection"),
        already_existed=False,
    )


@app.get(
    "/documents",
    response_model=DocumentListResponse,
    tags=["Ingestion"],
    summary="List all PDFs ingested this session",
)
async def list_documents():
    """Returns metadata for every PDF ingested since the server started."""
    records = [DocumentRecord(**v) for v in INGESTED_DOCS.values()]
    return DocumentListResponse(total=len(records), documents=records)


@app.post(
    "/ask",
    response_model=QuestionResponse,
    tags=["Agent"],
    summary="Ask a question — a supervisor agent consults the PDF and/or web specialists",
)
async def ask_question(payload: QuestionRequest):
    """
    Submit a question.

    **supervisor mode (default)** — a supervisor agent decides which specialists to
    consult and combines their answers:

    1. **PDF agent** searches your uploaded documents (AstraDB).
    2. **Web agent** searches the web and reads the most relevant pages.
    3. For questions that need both, the supervisor calls them **in parallel**.

    **router mode** — the original pipeline: route to AstraDB *or* web crawl, retrieve,
    generate. Select it with `AGENT_MODE=router`, or per request with `"mode": "router"`.
    """
    start = time.perf_counter()
    mode = payload.mode or get_agent_mode()
    top_k = payload.top_k or 4
    max_web_results = payload.max_web_results or WEB_SEARCH_MAX_RESULTS
    logger.info("Received question (mode=%s): %s", mode, payload.question)

    agent_mode = mode
    agents_called: list[str] = []
    answer = ""
    route_decision = "UNKNOWN"
    retrieved_docs: list[dict] = []
    crawled_pages: list[dict] = []

    # Both paths are blocking (several LLM calls), so they run in a worker thread.
    # Calling them directly from this async function would freeze the event loop,
    # including /health, which the ALB uses to decide whether the task is alive.
    if mode == "supervisor":
        try:
            run = await run_in_threadpool(
                run_supervisor,
                payload.question,
                top_k=top_k,
                max_web_results=max_web_results,
                session_docs=[d["filename"] for d in INGESTED_DOCS.values()],
            )
        except Exception as exc:
            logger.error("Supervisor error: %s", exc)
            raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}")

        if run.agents_called:
            answer = run.answer
            route_decision = run.route_decision
            agents_called = run.agents_called
            retrieved_docs = run.retrieved_docs
            crawled_pages = run.crawled_pages
        else:
            # An answer that consulted no specialist is not grounded in any source.
            logger.warning("Supervisor consulted no specialist; falling back to the router.")
            agent_mode = "router_fallback"

    if agent_mode != "supervisor":
        try:
            final_state = await run_in_threadpool(
                AGENT.invoke,
                {
                    "messages": [HumanMessage(content=payload.question)],
                    "route_decision": "",
                    "retrieved_docs": [],
                    "crawled_pages": [],
                    "top_k": top_k,
                    "max_web_results": max_web_results,
                },
            )
        except Exception as exc:
            logger.error("Agent error: %s", exc)
            raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}")

        answer = final_state["messages"][-1].content
        route_decision = final_state.get("route_decision", "UNKNOWN")
        retrieved_docs = final_state.get("retrieved_docs", [])
        crawled_pages = final_state.get("crawled_pages", [])

    duration = round(time.perf_counter() - start, 3)

    return QuestionResponse(
        question=payload.question,
        route_decision=route_decision,
        answer=answer,
        retrieved_documents=[
            RetrievedDocument(
                rank=doc["rank"],
                source=doc["source"],
                content=doc["content"],
                metadata=doc.get("metadata", {}),
            )
            for doc in retrieved_docs
        ],
        crawled_pages=[CrawledPage(**p) for p in crawled_pages],
        duration_seconds=duration,
        agent_mode=agent_mode,
        agents_called=agents_called,
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Utility"],
    summary="Service health check",
)
async def health_check():
    """Returns configuration info without making any external API calls."""
    return HealthResponse(
        status="ok",
        llm_model=get_llm_model(),
        embedding_model=openrouter_model,
        astradb_collection=os.getenv("ASTRA_DB_COLLECTION", "default_collection"),
        ingested_documents=len(INGESTED_DOCS),
        agent_mode=get_agent_mode(),
    )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error("Unhandled exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred. Check server logs for details."},
    )


# ============================================================================
# ENTRYPOINT
# ============================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "langgraph_pdf_webcrawl_router_agent:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )