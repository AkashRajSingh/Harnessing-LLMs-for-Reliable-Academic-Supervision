"""Module 3: student-request detection, classification, and follow-up resolution."""

from __future__ import annotations

import datetime
import json
import uuid
from typing import Any, Dict, List, Literal, Optional

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph
from typing_extensions import TypedDict

from unified_state import AcademicSupervisionState, append_audit
from llm_utils import get_llm
from checkpointer import get_checkpointer

# ---------------------------------------------------------------------------
# Internal state — private to this module's sub-graph
# ---------------------------------------------------------------------------

class _M3State(TypedDict):
    """
    Private working state for the internal LangGraph sub-graph.
    Never exposed outside this module.
    Populated from AcademicSupervisionState at entry; results extracted at exit.
    """
    thread_id:    str
    student_id:   int
    professor_id: int
    message_text: str

    request_detected:          Optional[bool]
    request_type:              Optional[Literal["technical", "operational", "none"]]
    priority:                  Optional[Literal["high", "medium", "low"]]
    suggestion_text:           Optional[str]
    follow_up_question:        Optional[str]
    resolved:                  Optional[bool]
    request_id:                Optional[str]
    professor_request_created: bool
    email_status:              Optional[str]

    _audit: List[dict]   # internal trace; merged into unified audit_trace at exit


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------
# Literal { / } characters inside system messages are escaped as {{ / }}
# to prevent ChatPromptTemplate from treating them as variable placeholders.

_DETECT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an academic supervision assistant. "
        "Determine whether the student message is a REQUEST that needs a response or action. "
        "A REQUEST includes: "
        "(1) explicitly asking for help, guidance, or an explanation; "
        "(2) reporting a technical problem or error they are stuck on "
        "— treat this as an implicit request for help; "
        "(3) asking for a meeting, approval, extension, or any administrative action; "
        "(4) describing a problem and implicitly expecting assistance. "
        "NOT a request: pure compliments, thank-you messages, or status updates "
        "with no implied need for action. "
        "When in doubt, treat a described problem as a request for help. "
        "Reply ONLY with valid JSON, no markdown: "
        '{{\"request_detected\": true}} or {{\"request_detected\": false}}'
    )),
    ("human", "Student message: {message_text}"),
])

_CLASSIFY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an academic supervision assistant. "
        "Classify the student request as exactly one of: "
        "'technical' — code errors, methodology, tool usage, research technique. "
        "'operational' — scheduling, deadline extension, approval, resource access, administrative. "
        "Reply ONLY with valid JSON, no markdown: "
        '{{\"request_type\": \"technical\"}} or {{\"request_type\": \"operational\"}}'
    )),
    ("human", "Student request: {message_text}"),
])

_TECHNICAL_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an academic supervision assistant helping a student solve a technical problem. "
        "Provide 2-3 concise practical suggestions. "
        "For each suggestion also write a ready-made prompt the student can paste into "
        "ChatGPT or another LLM to get further help. "
        "Reply ONLY with valid JSON, no markdown: "
        '{{\"suggestion_text\": \"<your full suggestions here>\", '
        '\"follow_up_question\": \"Did this resolve your issue?\"}}'
    )),
    ("human", "Student technical request: {message_text}"),
])

_PRIORITY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an academic supervision assistant. "
        "Classify the urgency of this operational request:\n"
        "- 'high': urgent or blocking — missed deadline, urgent approval, grade dispute.\n"
        "- 'medium': important but not blocking — meeting request, moderate extension.\n"
        "- 'low': routine, non-urgent — general process question, minor preference.\n"
        "Reply ONLY with valid JSON, no markdown: "
        '{{\"priority\": \"high\"}} or {{\"priority\": \"medium\"}} or {{\"priority\": \"low\"}}'
    )),
    ("human", "Student operational request: {message_text}"),
])


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _call_llm_json(prompt_template: ChatPromptTemplate, variables: dict) -> dict:
    """
    Format a prompt, invoke the LLM, strip markdown fences, and return parsed JSON.
    Returns {"error": <raw>} if JSON parsing fails — callers must handle this.
    """
    messages = prompt_template.format_messages(**variables)
    response = get_llm().invoke(messages)
    raw = response.content.strip()

    if raw.startswith("```"):
        lines = raw.split("\n")
        raw = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"error": raw}


def _generate_request_id() -> str:
    """Return a short unique request ID in the format REQ-XXXXXXXX."""
    return "REQ-" + str(uuid.uuid4())[:8].upper()


def _parse_yes_no(raw: str) -> bool:
    """Parse a free-text human reply into True (resolved) or False (not resolved)."""
    cleaned = raw.strip().lower().replace(",", " ").replace(".", " ")
    words = cleaned.split()

    no_words = {"no", "nope", "nah", "not", "still", "false", "0", "unresolved"}
    yes_words = {
        "yes", "y", "yeah", "yep", "yup", "sure", "true", "1",
        "resolved", "fixed", "done", "worked", "works", "ok", "okay",
    }

    for w in words:
        if w in no_words:
            return False
    for w in words:
        if w in yes_words:
            return True
    return False


def _m3_trace(state: _M3State, step: str, detail: dict) -> list:
    """
    Append one timestamped entry to the module-internal audit list.
    Returns a new list — never mutates the existing one.
    """
    entry = {
        "step":      step,
        "detail":    detail,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    return list(state.get("_audit") or []) + [entry]


def _merge_audit(
    unified_state: dict,
    internal_audit: list,
    thread_id: str,
) -> list:
    """Merge internal audit entries into the unified audit_trace."""
    updated = list(unified_state.get("audit_trace") or [])
    for entry in (internal_audit or []):
        updated.append({
            "step":      entry["step"],
            "timestamp": entry["timestamp"],
            "thread_id": thread_id,
            "module":    "request_analysis",
            "detail":    entry.get("detail", {}),
        })
    return updated


# ---------------------------------------------------------------------------
# Internal graph nodes
# ---------------------------------------------------------------------------

def _intake(state: _M3State) -> _M3State:
    return {
        **state,
        "_audit": _m3_trace(state, "intake", {
            "thread_id":    state.get("thread_id"),
            "student_id":   state.get("student_id"),
            "message_text": str(state.get("message_text", ""))[:120],
        }),
    }


def _detect_request(state: _M3State) -> _M3State:
    message_text = state.get("message_text") or ""
    result = _call_llm_json(_DETECT_PROMPT, {"message_text": message_text})
    detected = bool(result.get("request_detected", False))
    return {
        **state,
        "request_detected": detected,
        "request_type":     None,
        "_audit": _m3_trace(state, "detect_request", {
            "llm_response":    result,
            "request_detected": detected,
        }),
    }


def _classify_request(state: _M3State) -> _M3State:
    message_text = state.get("message_text") or ""
    result = _call_llm_json(_CLASSIFY_PROMPT, {"message_text": message_text})
    request_type = result.get("request_type", "operational")
    if request_type not in ("technical", "operational"):
        request_type = "operational"
    return {
        **state,
        "request_type": request_type,
        "_audit": _m3_trace(state, "classify_request", {
            "llm_response": result,
            "request_type": request_type,
        }),
    }


def _technical_request(state: _M3State) -> _M3State:
    message_text = state.get("message_text") or ""
    result = _call_llm_json(_TECHNICAL_PROMPT, {"message_text": message_text})
    suggestion_text    = result.get("suggestion_text", "Please consult your course materials.")
    follow_up_question = result.get("follow_up_question", "Did this resolve your issue?")
    return {
        **state,
        "suggestion_text":    suggestion_text,
        "follow_up_question": follow_up_question,
        "_audit": _m3_trace(state, "technical_suggestions_generated", {
            "suggestion_text":    suggestion_text,
            "follow_up_question": follow_up_question,
        }),
    }


def _follow_up_resolution(state: _M3State) -> _M3State:
    """Human-in-the-loop checkpoint."""
    from langgraph.types import interrupt

    suggestion_text    = state.get("suggestion_text", "")
    follow_up_question = state.get("follow_up_question", "Did this resolve your issue?")

    # Pause graph — frontend receives this payload and must resume with user answer
    response = interrupt({
        "type":               "follow_up_resolution",
        "question":           follow_up_question,
        "suggestion_text":    suggestion_text,
        "instructions":       "Reply with yes/no or a natural-language answer.",
    })

    # response is the value passed back via Command(resume=...)
    raw_reply = str(response).strip() if response else ""
    resolved  = _parse_yes_no(raw_reply)

    return {
        **state,
        "resolved": resolved,
        "_audit": _m3_trace(state, "human_in_the_loop", {
            "raw_reply": raw_reply,
            "resolved":  resolved,
        }),
    }


def _operational_request(state: _M3State) -> _M3State:
    message_text = state.get("message_text") or ""
    result = _call_llm_json(_PRIORITY_PROMPT, {"message_text": message_text})
    priority = result.get("priority", "medium")
    if priority not in ("high", "medium", "low"):
        priority = "medium"
    return {
        **state,
        "priority": priority,
        "_audit": _m3_trace(state, "operational_priority_classified", {
            "llm_response": result,
            "priority":     priority,
        }),
    }


def _create_professor_request(state: _M3State) -> _M3State:
    request_id   = _generate_request_id()
    email_status = None

    if state.get("request_type") == "operational" and state.get("priority") == "high":
        email_body = (
            f"[AUTOMATED NOTIFICATION]\n"
            f"To       : Professor (ID: {state.get('professor_id', 'unknown')})\n"
            f"Subject  : High-Priority Student Request — {request_id}\n\n"
            f"Student  : {state.get('student_id', 'unknown')}\n"
            f"Thread   : {state.get('thread_id', 'unknown')}\n"
            f"Priority : HIGH\n"
            f"Request  : {str(state.get('message_text', ''))[:250]}"
        )
        # Simulated email — replace with real email tool in production.
        print("\n[EMAIL SIMULATION]")
        print(email_body)
        email_status = "Mail prepared — Mail sent"

    return {
        **state,
        "request_id":               request_id,
        "professor_request_created": True,
        "email_status":             email_status,
        "_audit": _m3_trace(state, "professor_request_created", {
            "request_id":   request_id,
            "email_status": email_status,
        }),
    }


def _no_action(state: _M3State) -> _M3State:
    reason = (
        "No request detected — chat continues normally."
        if not state.get("request_detected")
        else "Technical issue resolved — no professor request needed."
    )
    return {
        **state,
        "professor_request_created": False,
        "_audit": _m3_trace(state, "no_action", {"reason": reason}),
    }


def _close(state: _M3State) -> _M3State:
    """Terminal node — closes the internal audit trace."""
    return {
        **state,
        "_audit": _m3_trace(state, "module3_complete", {"status": "complete"}),
    }


# ---------------------------------------------------------------------------
# Conditional edge functions
# ---------------------------------------------------------------------------

def _route_after_detection(state: _M3State) -> str:
    return "classify_request" if state.get("request_detected") else "no_action"


def _route_after_classification(state: _M3State) -> str:
    return (
        "technical_request"
        if state.get("request_type") == "technical"
        else "operational_request"
    )


def _route_after_follow_up(state: _M3State) -> str:
    return "no_action" if state.get("resolved") is True else "create_professor_request"


# ---------------------------------------------------------------------------
# Internal sub-graph — compiled once at module import time
# ---------------------------------------------------------------------------

def _build_graph() -> StateGraph:
    """Build and compile the internal LangGraph sub-graph for Module 3."""
    g = StateGraph(_M3State)

    g.add_node("intake",                   _intake)
    g.add_node("detect_request",           _detect_request)
    g.add_node("classify_request",         _classify_request)
    g.add_node("technical_request",        _technical_request)
    g.add_node("follow_up_resolution",     _follow_up_resolution)
    g.add_node("operational_request",      _operational_request)
    g.add_node("create_professor_request", _create_professor_request)
    g.add_node("no_action",                _no_action)
    g.add_node("close",                    _close)

    g.set_entry_point("intake")

    g.add_edge("intake",                   "detect_request")
    g.add_edge("technical_request",        "follow_up_resolution")
    g.add_edge("operational_request",      "create_professor_request")
    g.add_edge("create_professor_request", "close")
    g.add_edge("no_action",                "close")
    g.add_edge("close",                    END)

    g.add_conditional_edges(
        "detect_request",
        _route_after_detection,
        {"classify_request": "classify_request", "no_action": "no_action"},
    )
    g.add_conditional_edges(
        "classify_request",
        _route_after_classification,
        {"technical_request": "technical_request", "operational_request": "operational_request"},
    )
    g.add_conditional_edges(
        "follow_up_resolution",
        _route_after_follow_up,
        {"no_action": "no_action", "create_professor_request": "create_professor_request"},
    )

    return g.compile(checkpointer=get_checkpointer())


# Lazy initialization — built on first call to avoid import-time side effects.
_graph = None


def _get_graph():
    """Return the compiled sub-graph, building it on first call."""
    global _graph
    if _graph is None:
        _graph = _build_graph()
    return _graph


# ---------------------------------------------------------------------------
# Public entry point — registered as a LangGraph node
# ---------------------------------------------------------------------------

def request_analysis_node(state: dict) -> dict:
    """Module 3 entry point — unified state interface."""
    # ── 1. Read inputs from unified state ────────────────────────────────────
    message_text = state.get("message_text") or state.get("query") or ""
    student_id   = state.get("student_id")   or 0
    professor_id = state.get("professor_id") or 0
    thread_id    = state.get("thread_id")    or str(uuid.uuid4())[:8]

    # ── 2. Guard: empty message — return null result immediately ─────────────
    if not message_text.strip():
        return {
            "module_outputs": {
                **(state.get("module_outputs") or {}),
                "request_analysis": {
                    "request_detected":          False,
                    "request_type":              "none",
                    "priority":                  None,
                    "suggestion_text":           None,
                    "follow_up_question":        None,
                    "resolved":                  None,
                    "request_id":                None,
                    "professor_request_created": False,
                    "email_status":              None,
                },
            },
            "audit_trace": append_audit(
                state,
                "request_analysis_skipped",
                {"reason": "message_text is empty"},
            ),
        }

    # ── 3. Build internal state and run sub-graph ────────────────────────────
    internal_initial: _M3State = {
        "thread_id":               thread_id,
        "student_id":              student_id,
        "professor_id":            professor_id,
        "message_text":            message_text,
        "request_detected":        None,
        "request_type":            None,
        "priority":                None,
        "suggestion_text":         None,
        "follow_up_question":      None,
        "resolved":                None,
        "request_id":              None,
        "professor_request_created": False,
        "email_status":            None,
        "_audit":                  [],
    }

    req_thread_id = f"req_{thread_id}_{uuid.uuid4().hex[:6]}"
    config = {"configurable": {"thread_id": req_thread_id}}
    final_internal = _get_graph().invoke(internal_initial, config=config)

    # ── 4. Extract RequestAnalysisOutput fields ──────────────────────────────
    _OUTPUT_KEYS = (
        "request_detected",
        "request_type",
        "priority",
        "suggestion_text",
        "follow_up_question",
        "resolved",
        "request_id",
        "professor_request_created",
        "email_status",
    )
    request_analysis_result = {k: final_internal.get(k) for k in _OUTPUT_KEYS}

    # ── 5. Merge internal audit into unified audit_trace ─────────────────────
    updated_audit = _merge_audit(
        unified_state=state,
        internal_audit=final_internal.get("_audit") or [],
        thread_id=thread_id,
    )

    # ── 6. Return partial update — ONLY module_outputs and audit_trace ───────
    return {
        "module_outputs": {
            **(state.get("module_outputs") or {}),   # preserve all other module outputs
            "request_analysis": request_analysis_result,
        },
        "audit_trace": updated_audit,
    }
