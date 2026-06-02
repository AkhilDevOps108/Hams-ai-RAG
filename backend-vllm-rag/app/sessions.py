from __future__ import annotations

from threading import Lock
from typing import List, Dict


class InMemorySessionStore:
    def __init__(self):
        self._store: Dict[str, List[Dict[str, str]]] = {}
        self._lock = Lock()

    def create_session(self, session_id: str) -> None:
        with self._lock:
            if session_id not in self._store:
                self._store[session_id] = []

    def append_message(self, session_id: str, role: str, text: str) -> None:
        with self._lock:
            if session_id not in self._store:
                self._store[session_id] = []
            self._store[session_id].append({"role": role, "text": text})

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        with self._lock:
            return list(self._store.get(session_id, []))

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            if session_id in self._store:
                del self._store[session_id]

    def clear_all(self) -> None:
        """Remove all stored sessions."""
        with self._lock:
            self._store.clear()


store = InMemorySessionStore()
