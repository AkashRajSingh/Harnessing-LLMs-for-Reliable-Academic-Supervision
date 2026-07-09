"""Module 6: structured chat-history summarisation for the supervisor dashboard."""

from __future__ import annotations

import datetime
import json
import logging
import re
from typing import Optional

from langchain_core.prompts import ChatPromptTemplate

from llm_utils import get_llm
from unified_state import AcademicSupervisionState, append_audit

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Maximum characters of chat history sent to the LLM.
# At ~4 chars/token this leaves plenty of room in a 128 k context.
MAX_HISTORY_CHARS: int = 24_000

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are an academic supervision assistant helping a professor review "
            "a student's conversation history.\n\n"
            "Analyse the chat transcript below and return ONLY valid JSON — "
            "no preamble, no markdown fences, no explanation.\n\n"
            "Required JSON structure:\n"
            "{{\n"
            '  "summary_text": "<2-4 sentence narrative summary for the professor>",\n'
            '  "key_topics": ["<topic 1>", "<topic 2>", ...],\n'
            '  "open_issues": ["<unresolved issue 1>", "<unresolved issue 2>", ...],\n'
            '  "last_activity_at": "<ISO 8601 timestamp of the most recent message, or null>"\n'
            "}}\n\n"
            "Rules:\n"
            "- key_topics: up to 5 dominant themes discussed.\n"
            "- open_issues: problems or questions the student raised that were "
            "not conclusively resolved. Empty list if none.\n"
            "- summary_text must be written for the professor (third person: "
            "'The student …').\n"
            "- If chat_history is empty, return all fields empty / null."
        ),
    ),
    (
        "human",
        (
            "Student ID: {student_id}\n"
            "Messages summarised: {message_count}\n\n"
            "Chat transcript:\n"
            "{transcript}"
        ),
    ),
])

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_transcript(chat_history: list[dict]) -> tuple[str, int]:
    """Convert a list of chat messages into a plain-text transcript."""
    lines = []
    for msg in chat_history or []:
        role    = str(msg.get("role", "unknown")).upper()
        content = str(msg.get("content", "")).strip()
        ts      = msg.get("timestamp", "")
        prefix  = f"[{ts}] " if ts else ""
        lines.append(f"{prefix}{role}: {content}")

    transcript = "\n".join(lines)
    if len(transcript) > MAX_HISTORY_CHARS:
        transcript = transcript[:MAX_HISTORY_CHARS] + "\n… [truncated]"

    return transcript, len(chat_history or [])


def _safe_parse(raw: str) -> dict:
    """Strip markdown fences and parse JSON. Returns {} on failure."""
    cleaned = re.sub(r"```json|```", "", raw).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {}


def _build_output_update(
    state: AcademicSupervisionState,
    updates: dict,
) -> dict:
    """
    Merge *updates* into module_outputs["chat_summary"] without touching
    any other module's section.
    """
    existing_outputs = dict(state.get("module_outputs") or {})
    existing_cs      = dict(existing_outputs.get("chat_summary") or {})
    existing_cs.update(updates)
    existing_outputs["chat_summary"] = existing_cs
    return {"module_outputs": existing_outputs}


# ---------------------------------------------------------------------------
# Public node
# ---------------------------------------------------------------------------


def chat_summary_node(state: AcademicSupervisionState) -> dict:
    """LangGraph node — Chat History Summarisation (Module 6)."""
    chat_history = state.get("chat_history") or []
    student_id   = state.get("student_id")
    professor_id = state.get("professor_id")

    # ── Guard: no chat history ───────────────────────────────────────────────
    if not chat_history:
        logger.info(
            "chat_summary_node | student=%s | no chat history — returning empty summary",
            student_id,
        )
        empty_output = {
            "student_id":          student_id,
            "summary_text":        "No conversation history found for this student.",
            "key_topics":          [],
            "open_issues":         [],
            "last_activity_at":    None,
            "messages_summarised": 0,
            "generated_at":        datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        return {
            **_build_output_update(state, empty_output),
            "audit_trace": append_audit(state, "chat_summary", {
                "student_id":   student_id,
                "professor_id": professor_id,
                "status":       "skipped",
                "reason":       "empty_chat_history",
            }),
        }

    # ── Build transcript ─────────────────────────────────────────────────────
    transcript, message_count = _build_transcript(chat_history)

    # ── LLM call ─────────────────────────────────────────────────────────────
    try:
        response = (
            _SUMMARY_PROMPT | get_llm()
        ).invoke({
            "student_id":    student_id or "unknown",
            "message_count": message_count,
            "transcript":    transcript,
        })
        parsed = _safe_parse(response.content)

        if not parsed:
            raise ValueError(f"JSON parse failed. Raw (first 300): {response.content[:300]}")

    except Exception as exc:
        logger.error("chat_summary_node | LLM call failed: %s", exc)
        return {
            "error": f"chat_summary_node: LLM call failed — {exc}",
            "audit_trace": append_audit(state, "chat_summary", {
                "student_id": student_id,
                "status":     "error",
                "message":    str(exc),
            }),
        }

    # ── Compose output ───────────────────────────────────────────────────────
    output = {
        "student_id":          student_id,
        "summary_text":        parsed.get("summary_text", ""),
        "key_topics":          parsed.get("key_topics", []),
        "open_issues":         parsed.get("open_issues", []),
        "last_activity_at":    parsed.get("last_activity_at"),
        "messages_summarised": message_count,
        "generated_at":        datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    logger.info(
        "chat_summary_node | student=%s messages=%d topics=%d open_issues=%d",
        student_id,
        message_count,
        len(output["key_topics"]),
        len(output["open_issues"]),
    )

    return {
        **_build_output_update(state, output),
        "audit_trace": append_audit(state, "chat_summary", {
            "student_id":          student_id,
            "professor_id":        professor_id,
            "messages_summarised": message_count,
            "topics_found":        len(output["key_topics"]),
            "open_issues_found":   len(output["open_issues"]),
            "status":              "ok",
        }),
    }
