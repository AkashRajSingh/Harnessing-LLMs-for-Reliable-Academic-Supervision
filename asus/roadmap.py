"""Module 4: LLM-as-judge roadmap generation with bounded retry and human approval."""

from __future__ import annotations

import datetime
import json
import os
import uuid
from typing import Any, Dict, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from checkpointer import get_checkpointer

from unified_state import AcademicSupervisionState, append_audit, create_initial_state
from llm_utils import get_llm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_LLM_MODEL         = os.environ.get("ROADMAP_LLM_MODEL", "gpt-4o-mini")
_LLM_TEMPERATURE   = float(os.environ.get("ROADMAP_LLM_TEMPERATURE", "0.4"))
_JUDGE_TEMPERATURE = float(os.environ.get("ROADMAP_JUDGE_TEMPERATURE", "0.0"))
_MAX_ITERATIONS    = int(os.environ.get("ROADMAP_MAX_ITERATIONS", "3"))
_JUDGE_PASS_SCORE  = float(os.environ.get("ROADMAP_JUDGE_PASS_SCORE", "0.75"))

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_GENERATION_SYSTEM = """\
You are an expert academic supervision advisor.
Your task is to create a structured research roadmap for a postgraduate student.

The roadmap must be practical, realistic, and aligned with academic supervision norms.
It must include all of the following fields — no field may be omitted.

Return ONLY valid JSON. No preamble, no markdown fences, no explanation.

Required JSON structure:
{{
  "objective": "One-sentence goal of the research.",
  "phases": [
    {{
      "phase_number": 1,
      "phase_name": "string",
      "description": "string",
      "duration_weeks": integer,
      "milestones": ["string", ...],
      "expected_outputs": ["string", ...]
    }}
  ],
  "total_duration_weeks": integer,
  "risks_and_blockers": ["string", ...],
  "next_step_recommendation": "string"
}}
"""

_GENERATION_HUMAN = """\
Student research request: {student_query}

Student profile: {student_profile}

Supervisor (professor_id): {professor_id}

{feedback_section}

Generate the roadmap now.
"""

_JUDGE_SYSTEM = """\
You are an expert academic roadmap evaluator.
You will be given a research roadmap. Evaluate it on six criteria:

1. clarity          — Is the roadmap easy to understand?
2. realism          — Are the timelines and workload realistic?
3. sequencing       — Are the phases in a logical order?
4. completeness     — Are all required fields present and filled?
5. alignment        — Does it match the student's stated goals?
6. feasibility      — Can a typical postgraduate student complete this?

Score each criterion from 0.0 to 1.0 and compute an overall score (simple average).

Return ONLY valid JSON. No preamble, no markdown fences, no explanation.

Required JSON structure:
{{
  "scores": {{
    "clarity":      float,
    "realism":      float,
    "sequencing":   float,
    "completeness": float,
    "alignment":    float,
    "feasibility":  float
  }},
  "overall_score": float,
  "verdict": "pass" or "fail",
  "strengths":    ["string", ...],
  "weaknesses":   ["string", ...],
  "improvements": ["string", ...]
}}

Use verdict = "pass" if overall_score >= {pass_threshold}, else "fail".
"""

_JUDGE_HUMAN = """\
Student query: {student_query}

Roadmap to evaluate:
{roadmap_json}

Evaluate the roadmap now.
"""

_generation_prompt = ChatPromptTemplate.from_messages([
    ("system", _GENERATION_SYSTEM),
    ("human",  _GENERATION_HUMAN),
])

_judge_prompt = ChatPromptTemplate.from_messages([
    ("system", _JUDGE_SYSTEM),
    ("human",  _JUDGE_HUMAN),
])

# ---------------------------------------------------------------------------
# LLM chains  (built lazily so the module can be imported without an API key)
# ---------------------------------------------------------------------------

def _get_generation_chain():
    llm = ChatOpenAI(model=_LLM_MODEL, temperature=_LLM_TEMPERATURE)
    return _generation_prompt | llm


def _get_judge_chain():
    llm = ChatOpenAI(model=_LLM_MODEL, temperature=_JUDGE_TEMPERATURE)
    return _judge_prompt | llm


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_json_response(raw: str, context: str = "") -> dict:
    """
    Strip optional markdown fences and parse JSON from an LLM response.
    Raises ValueError with context info if parsing fails.
    """
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = (
            "\n".join(lines[1:-1])
            if lines[-1].strip() == "```"
            else "\n".join(lines[1:])
        )
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"JSON parse error [{context}]: {exc}\nRaw (first 300 chars): {raw[:300]}"
        ) from exc


def _read_student_query(state: AcademicSupervisionState) -> str:
    """
    Return the student's research request from unified state.
    Tries `query` first (Module 1 / routing convention), falls back to
    `message_text`. Returns empty string if neither is present.
    """
    return state.get("query") or state.get("message_text") or ""


def _get_scratch(state: AcademicSupervisionState) -> dict:
    """
    Read the module-private scratch dict.
    Location: state["module_outputs"]["roadmap"]["_scratch"]
    Returns {} if not yet initialised.
    """
    return (
        (state.get("module_outputs") or {})
        .get("roadmap") or {}
    ).get("_scratch") or {}


def _build_roadmap_output(scratch: dict, roadmap: dict) -> dict:
    """Assemble the dict written to module_outputs["roadmap"]."""
    return {
        "roadmap":         roadmap,
        "roadmap_version": scratch.get("roadmap_version", 0),
        "judge_score":     scratch.get("judge_score", 0.0),
        "human_approved":  scratch.get("human_approval", False),
        "thread_id":       scratch.get("thread_id", ""),
        "_scratch":        scratch,
    }


def _merge_module_outputs(state: AcademicSupervisionState, roadmap_output: dict) -> dict:
    """
    Return a module_outputs dict that preserves all other modules' outputs
    and overwrites only the "roadmap" key.
    """
    return {
        **(state.get("module_outputs") or {}),
        "roadmap": roadmap_output,
    }


# ---------------------------------------------------------------------------
# LangGraph node functions
# ---------------------------------------------------------------------------

def check_roadmap_node(state: AcademicSupervisionState) -> dict:
    """Node 1 — Check whether an approved roadmap already exists."""
    existing = (state.get("module_outputs") or {}).get("roadmap") or {}
    scratch  = existing.get("_scratch") or {}

    already_done = (
        bool(existing.get("roadmap"))
        and existing.get("human_approved") is True
    )

    new_scratch = {**scratch, "roadmap_exists": already_done}
    updated_output = {**existing, "_scratch": new_scratch}

    return {
        "module_outputs": _merge_module_outputs(state, updated_output),
        "audit_trace": append_audit(
            state,
            "check_roadmap_state",
            {"roadmap_exists": already_done},
        ),
    }


def generate_roadmap_node(state: AcademicSupervisionState) -> dict:
    """Node 2 — Generate (or regenerate) the student roadmap."""
    scratch         = _get_scratch(state)
    student_query   = _read_student_query(state)
    student_profile = state.get("student_profile") or {}
    professor_id    = state.get("professor_id") or "unknown"
    thread_id       = state.get("thread_id") or ""

    judge_feedback = scratch.get("judge_feedback", "")
    human_remarks  = scratch.get("human_remarks", "")

    feedback_parts = []
    if judge_feedback:
        feedback_parts.append(
            f"Previous judge feedback (incorporate this):\n{judge_feedback}"
        )
    if human_remarks:
        feedback_parts.append(
            f"Human supervisor rejection remarks (priority):\n{human_remarks}"
        )
    feedback_section = "\n\n".join(feedback_parts) if feedback_parts else "No prior feedback."

    response = _get_generation_chain().invoke({
        "student_query":    student_query,
        "student_profile":  json.dumps(student_profile, indent=2),
        "professor_id":     professor_id,
        "feedback_section": feedback_section,
    })

    roadmap = _parse_json_response(response.content, context="generate_roadmap")

    new_scratch = {
        **scratch,
        "roadmap_version": scratch.get("roadmap_version", 0) + 1,
        "iteration_count": 0,
        "judge_verdict":   "",
        "judge_feedback":  "",
        "judge_score":     0.0,
        "human_remarks":   "",
        "thread_id":       thread_id,
        "current_roadmap": roadmap,
    }

    return {
        "module_outputs": _merge_module_outputs(
            state, _build_roadmap_output(new_scratch, roadmap)
        ),
        "audit_trace": append_audit(
            state,
            "generate_roadmap",
            {
                "roadmap_version":  new_scratch["roadmap_version"],
                "feedback_present": bool(feedback_parts),
            },
        ),
    }


def judge_roadmap_node(state: AcademicSupervisionState) -> dict:
    """Node 3 — LLM-as-judge evaluation of the current roadmap."""
    scratch         = _get_scratch(state)
    student_query   = _read_student_query(state)
    current_roadmap = scratch.get("current_roadmap") or {}

    if not current_roadmap:
        new_scratch = {
            **scratch,
            "judge_verdict":  "fail",
            "judge_feedback": "No roadmap to judge.",
        }
        existing = (state.get("module_outputs") or {}).get("roadmap") or {}
        return {
            "module_outputs": _merge_module_outputs(
                state, {**existing, "_scratch": new_scratch}
            ),
            "audit_trace": append_audit(state, "judge_roadmap", {"error": "no_roadmap"}),
        }

    response = _get_judge_chain().invoke({
        "student_query":  student_query,
        "roadmap_json":   json.dumps(current_roadmap, indent=2),
        "pass_threshold": _JUDGE_PASS_SCORE,
    })

    evaluation    = _parse_json_response(response.content, context="judge_roadmap")
    overall_score = float(evaluation.get("overall_score", 0.0))
    verdict       = evaluation.get("verdict", "fail")
    weaknesses    = evaluation.get("weaknesses", [])
    improvements  = evaluation.get("improvements", [])

    feedback_lines = []
    if weaknesses:
        feedback_lines.append("Weaknesses: " + "; ".join(weaknesses))
    if improvements:
        feedback_lines.append("Improvements needed: " + "; ".join(improvements))
    judge_feedback = " | ".join(feedback_lines)

    new_scratch = {
        **scratch,
        "judge_score":     round(overall_score, 4),
        "judge_feedback":  judge_feedback,
        "judge_verdict":   verdict,
        "iteration_count": scratch.get("iteration_count", 0) + 1,
    }

    return {
        "module_outputs": _merge_module_outputs(
            state, _build_roadmap_output(new_scratch, current_roadmap)
        ),
        "audit_trace": append_audit(
            state,
            "judge_roadmap",
            {
                "iteration":     new_scratch["iteration_count"],
                "overall_score": new_scratch["judge_score"],
                "verdict":       verdict,
                "scores":        evaluation.get("scores", {}),
                "weaknesses":    weaknesses,
                "improvements":  improvements,
            },
        ),
    }


def optimize_roadmap_node(state: AcademicSupervisionState) -> dict:
    """Node 4 — Regenerate the roadmap incorporating judge feedback."""
    scratch = _get_scratch(state)

    intermediate_trace = append_audit(
        state,
        "optimize_roadmap",
        {"iteration": scratch.get("iteration_count", 0)},
    )
    state_with_audit = {**state, "audit_trace": intermediate_trace}

    return generate_roadmap_node(state_with_audit)


def human_approval_node(state: AcademicSupervisionState) -> dict:
    """Node 5 — Present the roadmap to a human and collect approval or rejection."""
    from langgraph.types import interrupt

    scratch         = _get_scratch(state)
    current_roadmap = scratch.get("current_roadmap") or {}
    roadmap_version = scratch.get("roadmap_version", 1)
    judge_score     = scratch.get("judge_score", 0.0)

    _approval_words = {
        "y", "yes", "ok", "okay", "approve", "approved",
        "fine", "good", "accept", "accepted", "sure", "yep", "yup",
        "looks good", "looks fine", "correct", "perfect", "great",
    }
    _rejection_words = {
        "no", "n", "nope", "nah", "reject", "rejected", "wrong", "false", "0",
    }

    # Pause graph — frontend receives this payload
    response = interrupt({
        "type":            "approve_roadmap",
        "question":        "Do you approve this roadmap?",
        "roadmap_version": roadmap_version,
        "judge_score":     judge_score,
        "roadmap":         current_roadmap,
        "instructions":    "Reply with {approved: 'yes'} or {approved: 'no', remarks: '...'}.",
    })

    # Parse the resumed response
    if isinstance(response, dict):
        raw_decision = str(response.get("approved", "")).strip().lower()
        remarks      = str(response.get("remarks", "")).strip()
    else:
        raw_decision = str(response).strip().lower()
        remarks      = ""

    # Check rejection words first, then approval words
    words = raw_decision.replace(",", " ").replace(".", " ").split()
    approved = False
    for w in words:
        if w in _rejection_words:
            approved = False
            break
    else:
        for w in words:
            if w in _approval_words:
                approved = True
                break
        else:
            if raw_decision in _approval_words:
                approved = True

    new_scratch = {
        **scratch,
        "human_approval": approved,
        "human_remarks":  remarks,
    }

    return {
        "module_outputs": _merge_module_outputs(
            state, _build_roadmap_output(new_scratch, current_roadmap)
        ),
        "audit_trace": append_audit(
            state,
            "human_approval",
            {
                "approved": approved,
                "remarks":  remarks if not approved else "",
            },
        ),
    }


def final_output_node(state: AcademicSupervisionState) -> dict:
    """Node 6 — Seal the approved roadmap as the clean public output."""
    scratch         = _get_scratch(state)
    current_roadmap = scratch.get("current_roadmap") or {}

    clean_output = {
        "roadmap":         current_roadmap,
        "roadmap_version": scratch.get("roadmap_version", 0),
        "judge_score":     scratch.get("judge_score", 0.0),
        "human_approved":  True,
        "thread_id":       state.get("thread_id") or scratch.get("thread_id", ""),
        "approved_at":     datetime.datetime.now(datetime.timezone.utc).isoformat(),
        # _scratch intentionally omitted
    }

    return {
        "module_outputs": _merge_module_outputs(state, clean_output),
        "audit_trace": append_audit(
            state,
            "final_output",
            {
                "roadmap_version": clean_output["roadmap_version"],
                "judge_score":     clean_output["judge_score"],
                "approved_at":     clean_output["approved_at"],
            },
        ),
    }


# ---------------------------------------------------------------------------
# Routing functions
# ---------------------------------------------------------------------------

def _route_after_check(state: AcademicSupervisionState) -> str:
    """Already approved → skip generation. Otherwise → generate."""
    if _get_scratch(state).get("roadmap_exists"):
        return "final_output_node"
    return "generate_roadmap_node"


def _route_after_judge(state: AcademicSupervisionState) -> str:
    """
    pass               → human_approval_node
    fail + room left   → optimize_roadmap_node
    fail + max reached → human_approval_node  (best-effort)
    """
    scratch   = _get_scratch(state)
    verdict   = scratch.get("judge_verdict", "fail")
    iteration = scratch.get("iteration_count", 0)

    if verdict == "pass":
        return "human_approval_node"
    if iteration < _MAX_ITERATIONS:
        return "optimize_roadmap_node"
    return "human_approval_node"


def _route_after_human(state: AcademicSupervisionState) -> str:
    """Approved → finalize. Rejected → regenerate with remarks."""
    if _get_scratch(state).get("human_approval"):
        return "final_output_node"
    return "generate_roadmap_node"


# ---------------------------------------------------------------------------
# Graph factory
# ---------------------------------------------------------------------------

def build_roadmap_graph() -> StateGraph:
    """Compile and return the roadmap LangGraph."""
    graph = StateGraph(AcademicSupervisionState)

    graph.add_node("check_roadmap_node",    check_roadmap_node)
    graph.add_node("generate_roadmap_node", generate_roadmap_node)
    graph.add_node("judge_roadmap_node",    judge_roadmap_node)
    graph.add_node("optimize_roadmap_node", optimize_roadmap_node)
    graph.add_node("human_approval_node",   human_approval_node)
    graph.add_node("final_output_node",     final_output_node)

    graph.set_entry_point("check_roadmap_node")

    graph.add_conditional_edges(
        "check_roadmap_node",
        _route_after_check,
        {
            "final_output_node":     "final_output_node",
            "generate_roadmap_node": "generate_roadmap_node",
        },
    )

    graph.add_edge("generate_roadmap_node", "judge_roadmap_node")

    graph.add_conditional_edges(
        "judge_roadmap_node",
        _route_after_judge,
        {
            "human_approval_node":   "human_approval_node",
            "optimize_roadmap_node": "optimize_roadmap_node",
        },
    )

    graph.add_edge("optimize_roadmap_node", "judge_roadmap_node")

    graph.add_conditional_edges(
        "human_approval_node",
        _route_after_human,
        {
            "final_output_node":     "final_output_node",
            "generate_roadmap_node": "generate_roadmap_node",
        },
    )

    graph.add_edge("final_output_node", END)

    return graph.compile(checkpointer=get_checkpointer())


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_roadmap_workflow(
    state: Optional[AcademicSupervisionState] = None,
    *,
    student_id:      Optional[int]  = None,
    professor_id:    Optional[int]  = None,
    student_query:   Optional[str]  = None,
    student_profile: Optional[dict] = None,
) -> dict:
    """Run the roadmap generation workflow and return the final roadmap output."""
    if state is None:
        state = create_initial_state(
            student_id   = student_id,
            professor_id = professor_id,
            query        = student_query,
        )
        if student_profile:
            state["student_profile"] = student_profile

    thread_id = state.get("thread_id") or str(uuid.uuid4())[:8]
    config    = {"configurable": {"thread_id": thread_id}}

    graph = build_roadmap_graph()
    final_state = graph.invoke(state, config=config)

    return (final_state.get("module_outputs") or {}).get("roadmap") or {}
