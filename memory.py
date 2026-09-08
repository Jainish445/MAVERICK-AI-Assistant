# ─────────────────────────────────────────────
#  memory.py  –  Persistent long-term memory via ChromaDB
#                (MAVERICK — stored entirely on this machine)
# ─────────────────────────────────────────────

import os
import uuid
from datetime import datetime

import chromadb
from config import MEMORY_PATH


class MaverickMemory:
    """
    Two ChromaDB collections:
      - user_facts  : facts and preferences the user asks MAVERICK to remember
      - past_convos : summaries of previous sessions for long-term context
    """

    def __init__(self):
        os.makedirs(MEMORY_PATH, exist_ok=True)
        self.last_error = None
        self._client = chromadb.PersistentClient(path=MEMORY_PATH)

        self.facts = self._client.get_or_create_collection(
            name="user_facts",
            metadata={"description": "User facts and preferences"},
        )
        self.convos = self._client.get_or_create_collection(
            name="past_convos",
            metadata={"description": "Past conversation summaries"},
        )

    # ── Facts ────────────────────────────────────────────────────────────────

    def save_fact(self, fact: str) -> str:
        try:
            self.facts.add(
                documents=[fact],
                ids=[f"fact_{uuid.uuid4().hex}"],
                metadatas=[{"timestamp": datetime.now().isoformat()}],
            )
            return f"Got it, I'll remember that: {fact}"
        except Exception as e:
            return f"Memory error: {e}"

    def get_relevant_facts(self, query: str, n: int = 3) -> list:
        try:
            count = self.facts.count()
            if count == 0:
                return []
            result = self.facts.query(
                query_texts=[query],
                n_results=min(n, count),
            )
            self.last_error = None
            return result["documents"][0] if result["documents"] else []
        except Exception as e:
            # Recording the failure matters. Swallowing it makes a broken store
            # indistinguishable from an empty one, which is how a corrupted
            # embedding model went unnoticed while every "remember this" was
            # quietly discarded.
            self.last_error = str(e)
            return []

    def healthy(self) -> tuple[bool, str]:
        """Round-trip the embedding model so a broken store is caught at start."""
        try:
            self.facts.count()
            self.facts.query(query_texts=["health check"], n_results=1)
            return True, ""
        except Exception as e:
            msg = str(e)
            if "onnx" in msg.lower() or "protobuf" in msg.lower():
                msg += ("\n  The ChromaDB embedding model looks corrupt. Delete "
                        r"%USERPROFILE%\.cache\chroma\onnx_models and let it "
                        "re-download, or re-extract onnx.tar.gz in that folder.")
            return False, msg

    def recall_facts(self, query: str) -> str:
        facts = self.get_relevant_facts(query, n=5)
        if facts:
            return "From memory:\n" + "\n".join(f"  - {f}" for f in facts)
        if getattr(self, "last_error", None):
            return (f"My memory store is not working, so I cannot answer that "
                    f"honestly:\n  {self.last_error}")
        return "I don't have anything stored in memory matching that."

    # ── Conversation summaries ───────────────────────────────────────────────

    def save_conversation_summary(self, summary: str):
        try:
            self.convos.add(
                documents=[summary],
                ids=[f"convo_{uuid.uuid4().hex}"],
                metadatas=[{"timestamp": datetime.now().isoformat()}],
            )
        except Exception:
            pass  # best-effort; don't crash on memory failures

    def get_relevant_conversations(self, query: str, n: int = 2) -> list:
        try:
            count = self.convos.count()
            if count == 0:
                return []
            result = self.convos.query(
                query_texts=[query],
                n_results=min(n, count),
            )
            return result["documents"][0] if result["documents"] else []
        except Exception:
            return []


# Back-compat alias for anything still importing the old name.
JarvisMemory = MaverickMemory
