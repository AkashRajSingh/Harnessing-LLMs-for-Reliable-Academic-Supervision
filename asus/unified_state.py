"""AcademicSupervisionState TypedDict and module output schemas."""

from __future__ import annotations

import datetime
import uuid
from typing import Any, Literal, Optional

from typing_extensions import TypedDict


# ---------------------------------------------------------------------------
# Sub-schemas
# ---------------------------------------------------------------------------

class IdentityState(TypedDict, total=False):
    """Who is interacting with the system and in which session."""
    user_id:      Optional[int]
    role:         Optional[Literal["student", "professor", "admin"]]
    student_id:   Optional[int]
    professor_id: Optional[int]
    thread_id:    Optional[str]

    # ── Supervision lifecycle ────────────────────────────────────────────────
    # "unmatched"  — student has not been paired with a supervisor yet
    # "pending"    — matching ran; waiting for professor approval
    # "matched"    — professor approved; roadmap not yet generated
    # "active"     — roadmap exists + approved; normal chat mode
    supervision_status: Optional[Literal["unmatched", "pending", "matched", "active"]]

    # True once the professor has explicitly approved the match
    matching_approved: Optional[bool]


class InputState(TypedDict, total=False):
    """The user's raw message for the current turn."""
    message_text:          Optional[str]        # Module 3 primary name
    query:                 Optional[str]        # Module 1 / general alias for the same field
    pdf_path:              Optional[str]        # Module 2: path to uploaded progress report PDF
    preferred_departments:    Optional[list[str]]  # student-selected departments for matching filter
    preferred_research_areas: Optional[list[str]]  # student-selected research areas for matching filter


class ProfileState(TypedDict, total=False):
    """
    Structured profiles populated by Module 1 or loaded from the DB.
    Kept at the top level because multiple downstream modules read them.
    """
    student_profile:         Optional[dict]
    professor_profile:       Optional[dict]
    excluded_professor_ids:  Optional[list]   # professor_ids already rejected by this student


# ---------------------------------------------------------------------------
# Module-specific output schemas
# ---------------------------------------------------------------------------

class MatchingOutput(TypedDict, total=False):
    """Written by Module 1 (matching)."""
    top_matches:          Optional[list[dict]]   # backward compat: same as matched_professors
    professor_pool:       Optional[list[dict]]   # backward compat: same as matched_professors
    matched_professors:   Optional[list[dict]]   # top 10 ranked professors by similarity
    filtered_professors:  Optional[list[dict]]   # full pool after symbolic metadata filtering
    current_application:  Optional[dict]          # the professor currently being applied to
    audit_trace:          Optional[dict]


class ReportEvaluationOutput(TypedDict, total=False):
    """Written by Module 2 (progress report evaluation)."""
    confirmed_category:       Optional[str]
    category_confidence:      Optional[float]
    human_category_confirmed: Optional[bool]
    confirmed_summary:        Optional[dict]
    summary_confidence:       Optional[float]
    human_summary_confirmed:  Optional[bool]
    metadata:                 Optional[dict]
    thread_id:                Optional[str]


class RequestAnalysisOutput(TypedDict, total=False):
    """Written by Module 3 (request analysis)."""
    request_detected:          Optional[bool]
    request_type:              Optional[Literal["technical", "operational", "none"]]
    priority:                  Optional[Literal["high", "medium", "low"]]
    suggestion_text:           Optional[str]
    follow_up_question:        Optional[str]
    resolved:                  Optional[bool]
    request_id:                Optional[str]
    professor_request_created: Optional[bool]
    email_status:              Optional[str]


class RoadmapOutput(TypedDict, total=False):
    """Written by Module 4 (roadmap generation)."""
    roadmap:         Optional[dict]
    roadmap_version: Optional[int]
    judge_score:     Optional[float]
    human_approved:  Optional[bool]
    thread_id:       Optional[str]
    approved_at:     Optional[str]


class RiskAssessmentOutput(TypedDict, total=False):
    """Written by Module 5 (risk assessment)."""
    risk_level:      Optional[Literal["low", "medium", "high"]]
    raw_risk_score:  Optional[float]
    risk_reason:     Optional[str]
    risk_flags:      Optional[list[str]]
    score_breakdown: Optional[dict]
    thread_id:       Optional[str]


class ChatSummaryOutput(TypedDict, total=False):
    """Written by Module 6 (chat_summary) — professor-facing only."""
    student_id:          Optional[int]
    summary_text:        Optional[str]    # narrative paragraph for the professor
    key_topics:          Optional[list[str]]  # top discussion themes
    open_issues:         Optional[list[str]]  # unresolved problems mentioned
    last_activity_at:    Optional[str]    # ISO 8601 — latest message timestamp
    messages_summarised: Optional[int]   # how many messages were processed
    generated_at:        Optional[str]   # ISO 8601 UTC


class OpenRequestsOutput(TypedDict, total=False):
    """Written by Module 7 (open_requests) — professor-facing only."""
    open_requests:  Optional[list[dict]]   # each: {request_id, type, priority, text, created_at}
    total_count:    Optional[int]
    high_priority:  Optional[int]
    generated_at:   Optional[str]


class ModuleOutputsState(TypedDict, total=False):
    """
    Container for every module's private output.
    Each key is owned exclusively by one module.
    No module may write to another module's key.
    """
    matching:          Optional[MatchingOutput]
    report_evaluation: Optional[ReportEvaluationOutput]
    request_analysis:  Optional[RequestAnalysisOutput]
    roadmap:           Optional[RoadmapOutput]
    risk_assessment:   Optional[RiskAssessmentOutput]
    chat_summary:      Optional[ChatSummaryOutput]     # NEW — Module 6
    open_requests:     Optional[OpenRequestsOutput]    # NEW — Module 7


# ---------------------------------------------------------------------------
# Signals, Memory, System, Audit
# ---------------------------------------------------------------------------

class SignalsState(TypedDict, total=False):
    """Normalized [0, 1] behavioural/risk signals consumed by Module 5."""
    attendance_rate:          Optional[float]
    attendance_signal:        Optional[float]
    deadline_signal:          Optional[float]
    submission_delay_signal:  Optional[float]
    pending_action_signal:    Optional[float]
    activity_signal:          Optional[float]
    report_quality_signal:    Optional[float]
    days_until_deadline:      Optional[int]
    days_delayed:             Optional[int]
    pending_count:            Optional[int]
    interactions_per_week:    Optional[float]


class MemoryState(TypedDict, total=False):
    """Conversation history and retrieved documents for RAG."""
    chat_history:   Optional[list[dict]]   # [{role, content, timestamp?}, …]
    retrieved_docs: Optional[list[dict]]


class SystemState(TypedDict, total=False):
    """Cross-module routing, aggregated flags, and tool outputs."""
    decision:      Optional[str]
    risk_level:    Optional[Literal["low", "medium", "high"]]
    flags:         Optional[list[str]]
    final_answer:  Optional[str]
    tool_outputs:  Optional[dict]
    next_module:   Optional[str]
    error:         Optional[str]


class AuditState(TypedDict, total=False):
    """Append-only audit trail."""
    audit_trace: Optional[list[dict]]


# ---------------------------------------------------------------------------
# Master unified state
# ---------------------------------------------------------------------------

class AcademicSupervisionState(
    IdentityState,
    InputState,
    ProfileState,
    SignalsState,
    MemoryState,
    SystemState,
    AuditState,
    total=False,
):
    """Single unified LangGraph state for the Academic Supervision System."""
    module_outputs: Optional[ModuleOutputsState]


# ---------------------------------------------------------------------------
# Factory — create a valid empty state
# ---------------------------------------------------------------------------

def create_initial_state(
    user_id:                int  = None,
    role:                   str  = None,
    student_id:             int  = None,
    professor_id:           int  = None,
    thread_id:              str  = None,
    message_text:           str  = None,
    query:                  str  = None,
    pdf_path:               str  = None,
    supervision_status:     str  = None,
    matching_approved:      bool = None,
    preferred_departments:  list = None,
    preferred_research_areas: list = None,
    excluded_professor_ids: list = None,
) -> AcademicSupervisionState:
    """Return a fully initialized empty state with safe defaults."""
    return AcademicSupervisionState(
        # Identity
        user_id             = user_id,
        role                = role,
        student_id          = student_id,
        professor_id        = professor_id,
        thread_id           = thread_id or str(uuid.uuid4())[:8],
        # ── Keep None when caller doesn't specify ────────────────────────
        # This lets the DB-merge step in run_supervision_system() fill in
        # the real value.  The session_gate defaults to "unmatched" when it
        # reads None, so behaviour is unchanged for stateless runs.
        supervision_status  = supervision_status,       # None ≠ "unmatched"
        matching_approved   = matching_approved,         # None ≠ False

        # Input
        message_text          = message_text,
        query                 = query or message_text,
        pdf_path              = pdf_path,
        preferred_departments  = preferred_departments or [],
        preferred_research_areas = preferred_research_areas or [],

        # Profiles
        student_profile        = {},
        professor_profile      = {},
        excluded_professor_ids = excluded_professor_ids or [],

        # Module outputs — every key starts empty
        module_outputs = ModuleOutputsState(
            matching          = None,
            report_evaluation = None,
            request_analysis  = None,
            roadmap           = None,
            risk_assessment   = None,
            chat_summary      = None,
            open_requests     = None,
        ),

        # Signals
        attendance_rate         = None,
        attendance_signal       = None,
        deadline_signal         = None,
        submission_delay_signal = None,
        pending_action_signal   = None,
        activity_signal         = None,
        report_quality_signal   = None,
        days_until_deadline     = None,
        days_delayed            = None,
        pending_count           = None,
        interactions_per_week   = None,

        # Memory
        chat_history   = [],
        retrieved_docs = [],

        # System
        decision     = None,
        risk_level   = None,
        flags        = [],
        final_answer = None,
        tool_outputs = {},
        next_module  = None,
        error        = None,

        # Audit
        audit_trace = [],
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def append_audit(
    state:   AcademicSupervisionState,
    step:    str,
    details: dict,
) -> list[dict]:
    """
    Return a NEW audit_trace list with one entry appended.
    Never mutates the existing list.
    """
    trace = list(state.get("audit_trace") or [])
    trace.append({
        "step":      step,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "thread_id": state.get("thread_id", "unknown"),
        **details,
    })
    return trace


def promote_risk_to_system(state: AcademicSupervisionState) -> dict:
    """
    After Module 5 runs, promote risk_level and risk_flags to top-level system
    fields so the orchestration layer and UI can read them without digging into
    module_outputs.
    """
    risk_out = (state.get("module_outputs") or {}).get("risk_assessment") or {}
    return {
        "risk_level":  risk_out.get("risk_level"),
        "flags":       risk_out.get("risk_flags", []),
        "decision":    risk_out.get("risk_level"),
        "audit_trace": append_audit(state, "promote_risk", {
            "risk_level": risk_out.get("risk_level"),
            "flags":      risk_out.get("risk_flags", []),
        }),
    }
