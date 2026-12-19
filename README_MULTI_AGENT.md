# AgentFlo multi-agent refactor

## What changed
1. **Tool calling** - `agentflo/tools/`: `search_pdf_knowledge` (AstraDB), `web_search`, `crawl_page` are typed `@tool`s; the docstrings/descriptions are what the model reads to decide when to call them.
2. **Atomic agents** - `agentflo/agents/pdf_agent.py` (tool: AstraDB search) and `web_agent.py` (tools: web search, crawl). One job, own prompt, own tools, own module.
3. **Supervisor** - `agentflo/agents/supervisor.py` wraps each specialist as a tool (`ask_pdf_expert`, `ask_web_expert`). The model may call both in one turn; they run in parallel.

Add a fact-check agent later: new module + one `Expert(...)` entry in `default_experts`.

## Modes
- `AGENT_MODE=supervisor` (default) or `router` (the original graph, untouched).
- Per request: `{"mode": "router"}` in the `/ask` body, handy for A/B comparison.
- If the supervisor calls no specialist, `/ask` falls back to the router (`agent_mode: "router_fallback"`).
- Other env: `AGENT_LLM_MODEL`, `SUPERVISOR_RECURSION_LIMIT` (12), `SUBAGENT_RECURSION_LIMIT` (10).

## Response additions
`agent_mode`, `agents_called`; `route_decision` can now be `ASTRADB+WEB_CRAWL` or `NONE`.

## Security note
The model now chooses URLs to crawl, so all fetches go through an SSRF guard (public IPs only, redirects re-validated, 2 MB cap). The legacy router crawl uses it too.

## Run
    pip install -r requirements-agents.txt
    pytest tests -q        # fake LLM; no AWS/AstraDB/OpenRouter needed
The Dockerfile `COPY . .` already includes the `agentflo/` package.

## Not verified here
Tests use a scripted fake LLM. Tool-calling quality of your model via OpenRouter, and parallel tool calls, need a live evaluation: run the same questions with `mode: router` and `mode: supervisor`.
