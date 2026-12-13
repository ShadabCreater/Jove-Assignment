"""Long-term preference memory built on LangGraph's BaseStore / InMemoryStore."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

logger = logging.getLogger(__name__)

PREFERENCES_NAMESPACE_PREFIX = "user_preferences"


def create_preference_store(store_file_path: str | None = None) -> InMemoryStore:
    """Create an InMemoryStore hydrated from disk if a snapshot exists."""
    store = InMemoryStore()
    if not store_file_path:
        return store

    path = Path(store_file_path)
    if not path.exists():
        return store

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for user_id, prefs in raw.items():
                if isinstance(prefs, dict):
                    store.put((PREFERENCES_NAMESPACE_PREFIX, user_id), "defaults", prefs)
    except Exception as exc:
        logger.warning("Could not load long-term preference store from %s: %s", path, exc)
    return store


def persist_preference_store(store: BaseStore, store_file_path: str | None) -> None:
    """Persist user preferences from the LangGraph Store to a local JSON file."""
    if not store_file_path:
        return
    path = Path(store_file_path)
    try:
        existing: dict[str, Any] = {}
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except Exception:
                existing = {}

        if isinstance(store, InMemoryStore):
            items = store.search((PREFERENCES_NAMESPACE_PREFIX,))
            for item in items:
                if len(item.namespace) >= 2 and item.key == "defaults":
                    existing[item.namespace[1]] = item.value

        path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning("Could not persist preference store to %s: %s", path, exc)


def load_user_preferences(store: BaseStore | None, user_id: str) -> dict[str, Any]:
    """Read stored preferences (such as preferred currency) for a user."""
    if store is None or not user_id:
        return {}
    item = store.get((PREFERENCES_NAMESPACE_PREFIX, user_id), "defaults")
    if item is None or not isinstance(item.value, dict):
        return {}
    return dict(item.value)


def save_user_preferences(
    store: BaseStore | None,
    user_id: str,
    updates: dict[str, Any],
    store_file_path: str | None = None,
) -> dict[str, Any]:
    """Merge and save user preferences into the LangGraph Store."""
    if store is None or not user_id:
        return {}
    current = load_user_preferences(store, user_id)
    cleaned_updates = {k: v for k, v in updates.items() if v is not None and v != ""}
    if not cleaned_updates:
        return current
    merged = {**current, **cleaned_updates}
    store.put((PREFERENCES_NAMESPACE_PREFIX, user_id), "defaults", merged)
    persist_preference_store(store, store_file_path)
    return merged
