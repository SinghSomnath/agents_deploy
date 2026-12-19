"""
One place that knows how to build an agent.

langchain >= 1.0 provides `create_agent`. Older installs only have
`langgraph.prebuilt.create_react_agent`; the shim below gives both the same
call signature so the rest of the code does not care which one is installed.
"""

from typing import Any, Optional, Sequence

try:
    from langchain.agents import create_agent  # langchain >= 1.0
except ImportError:  # pragma: no cover - exercised only on older installs
    from langgraph.prebuilt import create_react_agent

    def create_agent(  # type: ignore[no-redef]
        model: Any,
        tools: Sequence[Any],
        *,
        system_prompt: Optional[str] = None,
        name: Optional[str] = None,
        **_: Any,
    ):
        return create_react_agent(model, tools, prompt=system_prompt, name=name)


def message_text(message: Any) -> str:
    """Plain text of a chat message; some providers return a list of content blocks."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)
