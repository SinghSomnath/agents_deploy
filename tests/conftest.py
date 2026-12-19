import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# The real `config` module loads AWS secrets / .env and talks to AstraDB at
# import. Tests install a stub so nothing external is ever touched.
if "config" not in sys.modules:
    from fakes import FakeVectorStore, ScriptedChatModel, ai

    stub = types.ModuleType("config")
    stub.openrouter_model = "stub-embedding-model"
    stub.openrouter_model_dimensions = 8
    stub.create_embeddings = lambda: object()
    stub.create_llm = lambda **kw: ScriptedChatModel(script=[ai("stub answer")])
    stub.create_vector_store = lambda embeddings: FakeVectorStore()
    sys.modules["config"] = stub
