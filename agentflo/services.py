"""
Lazily-created shared services.

The original script built the LLM, embeddings and AstraDB vector store at
import time. The tools and agents now live in separate modules and need the
same instances, so they come from here: created on first use, then cached.

`config` (which loads secrets from AWS Secrets Manager / .env and can call
sys.exit when something is missing) is imported inside the factories, so
importing agentflo never requires credentials. That is what lets the unit
tests run offline.
"""

from functools import lru_cache

from agentflo.settings import get_llm_model


@lru_cache(maxsize=1)
def get_llm():
    from config import create_llm

    return create_llm(
        model=get_llm_model(),
        temperature=0,
        app_title="LangGraph PDF WebCrawl Router Agent",
    )


@lru_cache(maxsize=1)
def get_embeddings():
    from config import create_embeddings

    return create_embeddings()


@lru_cache(maxsize=1)
def get_vector_store():
    from config import create_vector_store

    return create_vector_store(get_embeddings())
