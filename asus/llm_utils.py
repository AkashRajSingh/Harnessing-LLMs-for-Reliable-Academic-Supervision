"""Shared lazy ChatOpenAI singleton for all ASuS modules."""

from __future__ import annotations

import logging
import os
from typing import Optional

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------

DEFAULT_MODEL: str = "gpt-4o-mini"
DEFAULT_TEMPERATURE: float = 0.0

# ---------------------------------------------------------------------------
# Lazy singleton
# ---------------------------------------------------------------------------

_llm: Optional[ChatOpenAI] = None


def get_llm(
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
) -> ChatOpenAI:
    """Return the shared ChatOpenAI instance, initializing on first call."""
    global _llm
    if _llm is None:
        load_dotenv(override=True)
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key or api_key.startswith("your-"):
            raise EnvironmentError(
                "OPENAI_API_KEY is not set or is a placeholder. "
                "Set it in your .env file or as an environment variable."
            )
        _llm = ChatOpenAI(model=model, temperature=temperature)
        logger.info("LLM initialized: model=%s temperature=%s", model, temperature)
    return _llm


def reset_llm() -> None:
    """
    Reset the cached LLM instance. Useful for testing or
    when environment variables change at runtime.
    """
    global _llm
    _llm = None
