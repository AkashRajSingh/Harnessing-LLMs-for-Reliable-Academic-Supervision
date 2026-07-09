"""Module 5: deterministic weighted risk scoring with LLM narration shell."""

from __future__ import annotations

import datetime
import json
import logging
import uuid
from typing import Dict, List, Optional

from langchain_core.prompts import ChatPromptTemplate
from checkpointer import get_checkpointer
from langgraph.graph import END, StateGraph

from unified_state import AcademicSupervisionState, append_audit
from llm_utils import get_llm as _get_shared_llm

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Scoring configuration
# ---------------------------------------------------------------------------

# All weights must sum to 1.0 — edit only here; no other code needs changing.
SIGNAL_WEIGHTS: Dict[str, float] = {
    "attendance":        0.20,   # low attendance = higher risk
    "deadline":          0.25,   # approaching or overdue = higher risk
    "submission_delay":  0.20,   # delayed submissions = higher risk
    "pending_actions":   0.15,   # unresolved requests = higher risk
    "activity":          0.10,   # low interaction frequency = higher risk
    "report_quality":    0.10,   # weak/incomplete report = higher risk
}

assert abs(sum(SIGNAL_WEIGHTS.values()) - 1.0) < 1e-6, (
    f"SIGNAL_WEIGHTS must sum to 1.0. Got {sum(SIGNAL_WEIGHTS.values())}"
)

# score < low  → "low"  |  score < high → "medium"  |  score >= high → "high"
RISK_THRESHOLDS: Dict[str, float] = {
    "low":  0.35,
    "high": 0.65,
}

# Signal fields present directly in unified state (already normalized [0,1])
_DIRECT_SIGNAL_KEYS: List[str] = [
    "attendance_signal",
    "deadline_signal",
    "submission_delay_signal",
    "pending_action_signal",
    "activity_signal",
    "report_quality_signal",
]

# Raw metric fields that this module converts to signals
_RAW_METRIC_KEYS: List[str] = [
    "attendance_rate",
    "days_until_deadline",
    "days_delayed",
    "pending_count",
    "interactions_per_week",
]

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

_RISK_REASON_PROMPT = """\
You are an academic supervision assistant. A student's supervision risk has been
assessed using a deterministic scoring system. Your job is to write a clear,
concise explanation of the risk level for the supervising professor.

Risk Level: {risk_level}
Risk Score: {raw_risk_score} (scale 0.0 to 1.0, higher = more risk)

Score Breakdown:
{score_breakdown}

Active Risk Flags:
{risk_flags}

Write a 2-3 sentence explanation that:
1. States the risk level and score clearly.
2. Highlights the top contributing factors by name.
3. Suggests one concrete action the professor should take.

Be specific. Do not use generic filler phrases.
Write in third person referring to "the student".
"""

# ---------------------------------------------------------------------------
# LLM — delegated to centralized llm_utils
# ---------------------------------------------------------------------------

def _get_llm():
    """Return the shared LLM instance from llm_utils."""
    return _get_shared_llm()


# ---------------------------------------------------------------------------
# Private utility helpers
# ---------------------------------------------------------------------------

def _clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp *value* to [min_val, max_val]."""
    return max(min_val, min(max_val, value))


def _safe_get(d: dict, *keys, default=None):
    """
    Safely traverse a nested dict with a chain of keys.
    Returns *default* if any key is absent or the value is None.
    """
    current = d
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key)
        if current is None:
            return default
    return current


def _get_risk_output(state: AcademicSupervisionState) -> dict:
    """
    Safely read the current risk_assessment sub-dict from module_outputs.
    Returns an empty dict if not yet populated — never raises KeyError.
    """
    return (
        (state.get("module_outputs") or {})
        .get("risk_assessment") or {}
    )


def _build_risk_update(
    state: AcademicSupervisionState,
    updates: dict,
) -> dict:
    """Merge *updates* into the existing risk_assessment section without"""
    existing_outputs = dict(state.get("module_outputs") or {})
    existing_risk    = dict(existing_outputs.get("risk_assessment") or {})
    existing_risk.update(updates)
    existing_outputs["risk_assessment"] = existing_risk
    return {"module_outputs": existing_outputs}


# ---------------------------------------------------------------------------
# Signal extractor functions
#
# Each extractor reads from the unified state in priority order:
#   1. Normalized signal field  (e.g. state["attendance_signal"])
#   2. Raw metric field         (e.g. state["attendance_rate"])
#   3. state["student_profile"] dict
#   4. module_outputs["report_evaluation"] — report quality proxy only
#
# Returns None if the signal cannot be derived from any source.
# None signals are skipped in scoring; their weight is redistributed.
# ---------------------------------------------------------------------------

def _extract_attendance_signal(state: AcademicSupervisionState) -> Optional[float]:
    """
    Attendance risk.  Risk = 1.0 - attendance_rate.
    Low attendance → high risk.
    """
    if state.get("attendance_signal") is not None:
        return _clamp(float(state["attendance_signal"]), 0.0, 1.0)

    rate = state.get("attendance_rate")
    if rate is not None:
        return _clamp(1.0 - float(rate), 0.0, 1.0)

    rate = _safe_get(state.get("student_profile") or {}, "attendance_rate")
    if rate is not None:
        return _clamp(1.0 - float(rate), 0.0, 1.0)

    return None


def _extract_deadline_signal(state: AcademicSupervisionState) -> Optional[float]:
    """
    Deadline proximity risk.
    Risk = clamp(1.0 - days_until_deadline / 30, 0, 1).
    Overdue (negative days) → risk = 1.0.
    """
    if state.get("deadline_signal") is not None:
        return _clamp(float(state["deadline_signal"]), 0.0, 1.0)

    days = state.get("days_until_deadline")
    if days is not None:
        return _clamp(1.0 - float(days) / 30.0, 0.0, 1.0)

    return None


def _extract_delay_signal(state: AcademicSupervisionState) -> Optional[float]:
    """
    Submission delay risk.
    Risk = clamp(days_delayed / 14, 0, 1).
    """
    if state.get("submission_delay_signal") is not None:
        return _clamp(float(state["submission_delay_signal"]), 0.0, 1.0)

    days = state.get("days_delayed")
    if days is not None:
        return _clamp(float(days) / 14.0, 0.0, 1.0)

    return None


def _extract_pending_signal(state: AcademicSupervisionState) -> Optional[float]:
    """
    Pending actions risk.
    Risk = clamp(pending_count / 5, 0, 1).
    """
    if state.get("pending_action_signal") is not None:
        return _clamp(float(state["pending_action_signal"]), 0.0, 1.0)

    count = state.get("pending_count")
    if count is not None:
        return _clamp(float(count) / 5.0, 0.0, 1.0)

    return None


def _extract_activity_signal(state: AcademicSupervisionState) -> Optional[float]:
    """
    Activity / interaction frequency risk.
    Risk = 1.0 - clamp(interactions_per_week / 3, 0, 1).
    """
    if state.get("activity_signal") is not None:
        return _clamp(float(state["activity_signal"]), 0.0, 1.0)

    freq = state.get("interactions_per_week")
    if freq is not None:
        return _clamp(1.0 - float(freq) / 3.0, 0.0, 1.0)

    return None


def _extract_report_quality_signal(state: AcademicSupervisionState) -> Optional[float]:
    """Report quality risk.  Risk = 1.0 - quality_score."""
    if state.get("report_quality_signal") is not None:
        return _clamp(float(state["report_quality_signal"]), 0.0, 1.0)

    report_eval  = _safe_get(state, "module_outputs", "report_evaluation") or {}
    summary_conf = report_eval.get("summary_confidence")
    if summary_conf is not None:
        # low summary_confidence → poor quality → higher risk
        return _clamp(1.0 - float(summary_conf), 0.0, 1.0)

    score = _safe_get(state.get("student_profile") or {}, "report_quality_score")
    if score is not None:
        return _clamp(1.0 - float(score), 0.0, 1.0)

    return None


def _extract_all_signals(state: AcademicSupervisionState) -> dict:
    """
    Call every extractor and return a dict of {signal_name: value | None}.
    The keys match SIGNAL_WEIGHTS exactly.
    """
    return {
        "attendance":       _extract_attendance_signal(state),
        "deadline":         _extract_deadline_signal(state),
        "submission_delay": _extract_delay_signal(state),
        "pending_actions":  _extract_pending_signal(state),
        "activity":         _extract_activity_signal(state),
        "report_quality":   _extract_report_quality_signal(state),
    }


def _compute_weighted_score(
    extracted: dict,
    weights:   Dict[str, float],
) -> tuple:
    """Compute weighted risk score, score_breakdown, and risk_flags."""
    available = {
        name: {
            "raw_signal": round(float(value), 4),
            "weight":     weights[name],
        }
        for name, value in extracted.items()
        if value is not None and name in weights
    }

    if not available:
        return 0.0, {}, []

    total_weight    = sum(s["weight"] for s in available.values())
    score_breakdown: dict = {}
    weighted_sum    = 0.0
    risk_flags: List[str] = []

    for signal_name, data in available.items():
        adjusted_weight = data["weight"] / total_weight
        weighted_score  = data["raw_signal"] * adjusted_weight

        score_breakdown[signal_name] = {
            "raw_signal":      data["raw_signal"],
            "weight":          round(data["weight"], 4),
            "adjusted_weight": round(adjusted_weight, 4),
            "weighted_score":  round(weighted_score, 4),
        }
        weighted_sum += weighted_score

        if data["raw_signal"] >= 0.85:
            risk_flags.append(f"CRITICAL: {signal_name} signal = {data['raw_signal']}")
        elif data["raw_signal"] >= 0.65:
            risk_flags.append(f"WARNING: {signal_name} signal = {data['raw_signal']}")

    raw_risk_score = round(_clamp(weighted_sum, 0.0, 1.0), 4)
    return raw_risk_score, score_breakdown, risk_flags


def _classify_risk_level(
    score:      float,
    flags:      List[str],
    thresholds: Dict[str, float],
) -> tuple:
    """Convert a numeric score into a risk_level label, with flag-based override."""
    if score < thresholds["low"]:
        risk_level = "low"
    elif score < thresholds["high"]:
        risk_level = "medium"
    else:
        risk_level = "high"

    has_critical     = any("CRITICAL" in f for f in flags)
    has_warning      = any("WARNING" in f for f in flags)
    override_applied = False

    if has_critical and risk_level != "high":
        risk_level       = "high"
        override_applied = True
    elif has_warning and risk_level == "low":
        risk_level       = "medium"
        override_applied = True

    return risk_level, override_applied


def _build_rule_based_reason(
    risk_out: dict,
) -> str:
    """
    Deterministic fallback reason when the LLM call fails.
    Uses the top two weighted contributors from score_breakdown.
    """
    top_signals = sorted(
        (risk_out.get("score_breakdown") or {}).items(),
        key=lambda x: x[1].get("weighted_score", 0),
        reverse=True,
    )[:2]
    top_names = ", ".join(name for name, _ in top_signals)
    return (
        f"Risk level is {risk_out.get('risk_level')} "
        f"(score: {risk_out.get('raw_risk_score')}). "
        f"Top contributing factors: {top_names}. "
        f"Supervisor should review these areas with the student promptly."
    )


# ---------------------------------------------------------------------------
# LangGraph node functions
# ---------------------------------------------------------------------------

def intake_node(state: AcademicSupervisionState) -> dict:
    """Node 1 — Validate the incoming unified state and log available sources."""
    direct_signals  = [k for k in _DIRECT_SIGNAL_KEYS if state.get(k) is not None]
    raw_metrics     = [k for k in _RAW_METRIC_KEYS     if state.get(k) is not None]
    report_eval_out = _safe_get(state, "module_outputs", "report_evaluation") or {}
    has_report_conf = report_eval_out.get("summary_confidence") is not None
    student_profile = state.get("student_profile") or {}
    has_any_input   = bool(
        direct_signals or raw_metrics
        or has_report_conf
        or student_profile.get("attendance_rate")
    )

    if not has_any_input:
        return {
            "error": "No input signals, raw metrics, or report output available.",
            "audit_trace": append_audit(state, "intake", {
                "status":  "error",
                "message": "No input signals available from any source.",
            }),
        }

    logger.info(
        "intake | student=%s direct=%s raw=%s",
        state.get("student_id"), direct_signals, raw_metrics,
    )

    return {
        "audit_trace": append_audit(state, "intake", {
            "student_id":      state.get("student_id"),
            "professor_id":    state.get("professor_id"),
            "direct_signals":  direct_signals,
            "raw_metrics":     raw_metrics,
            "has_report_eval": bool(report_eval_out),
            "has_report_conf": has_report_conf,
            "has_profile":     bool(student_profile),
            "status":          "ok",
        }),
    }


def extract_signals_node(state: AcademicSupervisionState) -> dict:
    """Node 2 — Extract and normalize all six risk signals."""
    if state.get("error"):
        return {}

    extracted   = _extract_all_signals(state)

    # ── Override report_quality with mean professor score (1..10) ──────────
    # Mapping: score 10 → signal 0.0 (no risk), score 1 → signal 1.0 (high risk).
    # This makes the professor's actual assessment the authoritative source
    # for the report_quality signal rather than a separate multiplier.
    prof_score_mean = None
    prof_score_status = "no_scores_yet"
    try:
        from database import AcademicDB
        _db = AcademicDB("./academic_supervision.db")
        sid = state.get("student_id")
        if sid is not None and hasattr(_db, "mean_professor_score"):
            prof_score_mean = _db.mean_professor_score(int(sid))
        if prof_score_mean is not None:
            rq_signal = (10.0 - float(prof_score_mean)) / 9.0
            rq_signal = max(0.0, min(1.0, rq_signal))
            extracted["report_quality"] = round(rq_signal, 4)
            prof_score_status = "applied"
    except Exception as _e:
        prof_score_status = f"error:{_e}"
        logger.warning("extract_signals | professor-score -> report_quality failed: %s", _e)

    available   = {k: round(v, 4) for k, v in extracted.items() if v is not None}
    unavailable = [k for k, v in extracted.items() if v is None]

    logger.info(
        "extract_signals | available=%s missing=%s prof_score_mean=%s",
        list(available.keys()), unavailable, prof_score_mean,
    )

    return {
        **_build_risk_update(state, {"extracted_signals": extracted}),
        "audit_trace": append_audit(state, "extract_signals", {
            "signals_extracted":  available,
            "signals_missing":    unavailable,
            "professor_score":    {
                "mean":    round(float(prof_score_mean), 2) if prof_score_mean is not None else None,
                "status":  prof_score_status,
                "maps_to": "report_quality",
            },
            "status":             "ok",
        }),
    }


def compute_score_node(state: AcademicSupervisionState) -> dict:
    """Node 3 — Compute the weighted deterministic risk score."""
    if state.get("error"):
        return {}

    extracted = _get_risk_output(state).get("extracted_signals") or {}

    raw_risk_score, score_breakdown, risk_flags = _compute_weighted_score(
        extracted, SIGNAL_WEIGHTS
    )

    # Professor-score adjustment was previously applied here as a multiplicative
    # factor. It is now handled upstream in extract_signals_node by injecting
    # the mean professor score directly into the report_quality signal (which
    # already has a weight in SIGNAL_WEIGHTS). This keeps scoring deterministic
    # and transparent — the professor's score participates in the weighted sum
    # rather than post-scaling it.
    logger.info(
        "compute_score | score=%.4f flags=%d", raw_risk_score, len(risk_flags)
    )

    return {
        **_build_risk_update(state, {
            "raw_risk_score":  raw_risk_score,
            "score_breakdown": score_breakdown,
            "risk_flags":      risk_flags,
        }),
        "audit_trace": append_audit(state, "compute_score", {
            "signals_used":    list(score_breakdown.keys()),
            "raw_risk_score":  raw_risk_score,
            "risk_flags":      risk_flags,
            "score_breakdown": score_breakdown,
            "status":          "ok",
        }),
    }


def apply_thresholds_node(state: AcademicSupervisionState) -> dict:
    """Node 4 — Convert raw_risk_score into a risk_level label."""
    if state.get("error"):
        return {}

    risk_out   = _get_risk_output(state)
    score      = risk_out.get("raw_risk_score", 0.0)
    flags      = risk_out.get("risk_flags", [])
    has_critical = any("CRITICAL" in f for f in flags)
    has_warning  = any("WARNING"  in f for f in flags)

    risk_level, override_applied = _classify_risk_level(score, flags, RISK_THRESHOLDS)

    logger.info(
        "apply_thresholds | level=%s override=%s", risk_level, override_applied
    )

    return {
        **_build_risk_update(state, {"risk_level": risk_level}),
        "audit_trace": append_audit(state, "apply_thresholds", {
            "raw_risk_score":     score,
            "risk_level":         risk_level,
            "override_applied":   override_applied,
            "has_critical_flags": has_critical,
            "has_warning_flags":  has_warning,
            "thresholds_used":    RISK_THRESHOLDS,
            "status":             "ok",
        }),
    }


def generate_reason_node(state: AcademicSupervisionState) -> dict:
    """Node 5 — Generate a human-readable explanation of the risk result."""
    if state.get("error"):
        return {}

    risk_out            = _get_risk_output(state)
    score_breakdown_str = json.dumps(risk_out.get("score_breakdown", {}), indent=2)
    flags_str           = "\n".join(risk_out.get("risk_flags", [])) or "None"

    try:
        prompt   = ChatPromptTemplate.from_template(_RISK_REASON_PROMPT)
        response = (prompt | _get_llm()).invoke({
            "risk_level":      risk_out.get("risk_level", "unknown"),
            "raw_risk_score":  risk_out.get("raw_risk_score", 0.0),
            "score_breakdown": score_breakdown_str,
            "risk_flags":      flags_str,
        })
        risk_reason = response.content.strip()
        source      = "llm"
    except Exception as exc:
        risk_reason = _build_rule_based_reason(risk_out)
        source      = f"rule_based_fallback (LLM error: {exc})"
        logger.warning("generate_reason | LLM failed, using fallback: %s", exc)

    logger.info("generate_reason | source=%s length=%d", source, len(risk_reason))

    return {
        **_build_risk_update(state, {"risk_reason": risk_reason}),
        "audit_trace": append_audit(state, "generate_reason", {
            "reason_source": source,
            "reason_length": len(risk_reason),
            "status":        "ok",
        }),
    }


def finalize_risk_node(state: AcademicSupervisionState) -> dict:
    """Node 6 — Seal the risk_assessment output and promote key fields to top level."""
    risk_out   = _get_risk_output(state)
    risk_level = risk_out.get("risk_level")
    risk_flags = risk_out.get("risk_flags", [])

    logger.info(
        "finalize_risk | level=%s score=%.4f flags=%d",
        risk_level,
        risk_out.get("raw_risk_score", 0.0),
        len(risk_flags),
    )

    return {
        **_build_risk_update(state, {
            "student_id":      state.get("student_id"),
            "professor_id":    state.get("professor_id"),
            "thread_id":       state.get("thread_id"),
            "weights_used":    SIGNAL_WEIGHTS,
            "thresholds_used": RISK_THRESHOLDS,
            "generated_at":    datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }),
        "risk_level":  risk_level,
        "flags":       risk_flags,
        "decision":    risk_level,
        "audit_trace": append_audit(state, "finalize_risk", {
            "risk_level":     risk_level,
            "raw_risk_score": risk_out.get("raw_risk_score"),
            "flags_count":    len(risk_flags),
            "status":         "complete",
        }),
    }


# ---------------------------------------------------------------------------
# Graph factory
# ---------------------------------------------------------------------------

def build_risk_assessment_graph() -> StateGraph:
    """Construct and compile the Module 5 LangGraph workflow."""
    graph = StateGraph(AcademicSupervisionState)

    graph.add_node("intake",           intake_node)
    graph.add_node("extract_signals",  extract_signals_node)
    graph.add_node("compute_score",    compute_score_node)
    graph.add_node("apply_thresholds", apply_thresholds_node)
    graph.add_node("generate_reason",  generate_reason_node)
    graph.add_node("finalize_risk",    finalize_risk_node)

    graph.set_entry_point("intake")
    graph.add_edge("intake",           "extract_signals")
    graph.add_edge("extract_signals",  "compute_score")
    graph.add_edge("compute_score",    "apply_thresholds")
    graph.add_edge("apply_thresholds", "generate_reason")
    graph.add_edge("generate_reason",  "finalize_risk")
    graph.add_edge("finalize_risk",    END)

    return graph.compile(checkpointer=get_checkpointer())


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def assess_student_risk(
    graph:          StateGraph,
    student_id:     Optional[int]  = None,
    professor_id:   Optional[int]  = None,
    existing_state: Optional[AcademicSupervisionState] = None,
    # Direct normalized signal overrides [0, 1]
    attendance_signal:       Optional[float] = None,
    deadline_signal:         Optional[float] = None,
    submission_delay_signal: Optional[float] = None,
    pending_action_signal:   Optional[float] = None,
    activity_signal:         Optional[float] = None,
    report_quality_signal:   Optional[float] = None,
    # Raw metric overrides (converted to signals internally)
    attendance_rate:         Optional[float] = None,
    days_until_deadline:     Optional[int]   = None,
    days_delayed:            Optional[int]   = None,
    pending_count:           Optional[int]   = None,
    interactions_per_week:   Optional[float] = None,
) -> AcademicSupervisionState:
    """Run the full risk assessment pipeline."""
    from unified_state import create_initial_state

    if existing_state is not None:
        state          = dict(existing_state)
        module_outputs = dict(state.get("module_outputs") or {})
        module_outputs.setdefault("risk_assessment", None)
        state["module_outputs"] = module_outputs
    else:
        state = create_initial_state(
            student_id   = student_id,
            professor_id = professor_id,
        )

    # Apply any explicit overrides (non-None args take priority)
    overrides = {
        "attendance_signal":       attendance_signal,
        "deadline_signal":         deadline_signal,
        "submission_delay_signal": submission_delay_signal,
        "pending_action_signal":   pending_action_signal,
        "activity_signal":         activity_signal,
        "report_quality_signal":   report_quality_signal,
        "attendance_rate":         attendance_rate,
        "days_until_deadline":     days_until_deadline,
        "days_delayed":            days_delayed,
        "pending_count":           pending_count,
        "interactions_per_week":   interactions_per_week,
    }
    for key, value in overrides.items():
        if value is not None:
            state[key] = value

    thread_id      = state.get("thread_id") or str(uuid.uuid4())[:8]
    state["thread_id"] = thread_id
    config         = {"configurable": {"thread_id": thread_id}}

    logger.info(
        "assess_student_risk | thread=%s student=%s",
        thread_id, state.get("student_id"),
    )

    return graph.invoke(state, config=config)
