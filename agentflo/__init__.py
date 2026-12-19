"""
agentflo — reusable tools, atomic agents and a supervisor for the
LangGraph PDF + web-crawl assistant.

Layout:
    settings.py     constants and env-driven settings (read lazily)
    context.py      per-request evidence collector (what was retrieved, who was called)
    services.py     lazily-created singletons: LLM, embeddings, AstraDB vector store
    web_utils.py    SSRF-safe page fetching, HTML cleaning, DuckDuckGo search
    tools/          typed @tool functions the models can call
    agents/         one module per specialist agent + the supervisor
    runner.py       run_supervisor(): the single entry point the API calls

Importing this package never touches the network or requires credentials;
everything that does is created lazily through `services`.
"""
