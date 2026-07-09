"""SQLite-backed LangGraph checkpointer for resume-after-interrupt."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Optional
from langgraph.checkpoint.sqlite import SqliteSaver

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default path — same directory as the main app DB
# ---------------------------------------------------------------------------

DEFAULT_CHECKPOINT_DB = "./langgraph_checkpoints.db"

# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_checkpointer = None
_conn = None


def get_checkpointer(db_path: str = DEFAULT_CHECKPOINT_DB) -> "SqliteSaver":
    """Return a shared SqliteSaver instance backed by a persistent SQLite file."""
    global _checkpointer, _conn

    if _checkpointer is not None:
        return _checkpointer

    

    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    # check_same_thread=False is required because Streamlit and LangGraph
    # may access the connection from different threads.
    _conn = sqlite3.connect(db_path, check_same_thread=False)
    _checkpointer = SqliteSaver(_conn)

    # SqliteSaver.setup() creates the checkpoint tables if they don't exist.
    _checkpointer.setup()

    logger.info("SqliteSaver checkpointer ready: %s", db_path)
    return _checkpointer


def reset_checkpointer() -> None:
    """Close and reset the shared checkpointer (for testing)."""
    global _checkpointer, _conn
    if _conn is not None:
        try:
            _conn.close()
        except Exception:
            pass
    _checkpointer = None
    _conn = None
