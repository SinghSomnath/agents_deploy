"""
Constants and settings.

Static crawl constants are plain module attributes. Anything driven by an
environment variable is a function, read at call time, because secrets and
.env values are loaded by config.py / aws_secrets.py *after* modules like
this one may already have been imported.
"""

import os

# ── Web crawl limits (unchanged from the original script) ───────────────────

# Number of URLs DuckDuckGo returns for a web-crawl query
WEB_SEARCH_MAX_RESULTS: int = 5

# Max characters kept from a single page (keeps LLM context manageable)
WEB_PAGE_MAX_CHARS: int = 4000

# HTTP request timeout in seconds
HTTP_TIMEOUT: int = 10

# Hard cap on bytes downloaded per page (defends against huge responses)
MAX_DOWNLOAD_BYTES: int = 2_000_000

# Redirect hops we follow manually (each hop is re-validated against SSRF rules)
MAX_REDIRECTS: int = 3

# User-agent sent with every crawl request
CRAWL_USER_AGENT: str = (
    "Mozilla/5.0 (compatible; LangGraphBot/1.0; +https://example.com/bot)"
)

# Domains that are unlikely to return useful plain text
BLOCKED_DOMAINS: frozenset[str] = frozenset({
    "youtube.com", "youtu.be", "twitter.com", "x.com",
    "instagram.com", "facebook.com", "tiktok.com",
    "linkedin.com", "reddit.com",
})

# ── Agent names (used for route labels and logging) ─────────────────────────

PDF_AGENT_NAME = "pdf_agent"
WEB_AGENT_NAME = "web_agent"

# ── Environment-driven settings (read lazily) ───────────────────────────────

VALID_AGENT_MODES = ("supervisor", "router")


def get_agent_mode() -> str:
    """
    AGENT_MODE=supervisor (default) -> multi-agent supervisor
    AGENT_MODE=router               -> the original single-router graph
    """
    mode = os.getenv("AGENT_MODE", "supervisor").strip().lower()
    return mode if mode in VALID_AGENT_MODES else "supervisor"


def get_llm_model() -> str:
    # Note: OPENROUTER_MODEL is the *embedding* model (see config.py), so it
    # must not be used as a fallback for the chat LLM.
    return os.getenv("AGENT_LLM_MODEL") or "qwen/qwen3.7-plus"


def get_supervisor_recursion_limit() -> int:
    """Max LangGraph steps for the supervisor (bounds runaway tool loops)."""
    return int(os.getenv("SUPERVISOR_RECURSION_LIMIT", "12"))


def get_subagent_recursion_limit() -> int:
    """Max LangGraph steps for each specialist agent."""
    return int(os.getenv("SUBAGENT_RECURSION_LIMIT", "10"))
