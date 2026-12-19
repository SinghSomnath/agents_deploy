"""Test doubles: a scripted chat model that supports tool calling, and a fake vector store."""

import itertools
import threading
from typing import Any, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

_ids = itertools.count(1)


def tool_call(name: str, **args) -> dict:
    return {"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}


def ai(content: str = "", tool_calls: Optional[list] = None) -> AIMessage:
    return AIMessage(content=content, tool_calls=tool_calls or [])


class ScriptedChatModel(BaseChatModel):
    """Replays a fixed list of AIMessages, one per model call; repeats the last."""

    script: List[Any]
    _calls: int = PrivateAttr(default=0)
    _seen: list = PrivateAttr(default_factory=list)
    _lock: Any = PrivateAttr(default_factory=threading.Lock)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    @property
    def calls(self) -> int:
        return self._calls

    @property
    def seen_messages(self) -> list:
        return self._seen

    def bind_tools(self, tools, **kwargs):  # tools are irrelevant to a scripted model
        return self

    def _generate(self, messages: List[BaseMessage], stop=None, run_manager=None, **kwargs):
        with self._lock:
            msg = self.script[min(self._calls, len(self.script) - 1)]
            self._calls += 1
            self._seen.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=msg)])


class FakeDoc:
    def __init__(self, content: str, **metadata):
        self.page_content = content
        self.metadata = metadata


class FakeVectorStore:
    def __init__(self, docs=None, error: Optional[Exception] = None):
        self.docs = docs or []
        self.error = error
        self.queries: list = []

    def similarity_search(self, query: str, k: int = 4):
        self.queries.append((query, k))
        if self.error:
            raise self.error
        return self.docs[:k]
