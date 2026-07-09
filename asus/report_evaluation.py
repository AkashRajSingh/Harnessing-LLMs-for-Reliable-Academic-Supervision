"""Module 2: HITL-gated progress-report evaluation (extract, classify, summarise)."""

from __future__ import annotations

import datetime
import json
import logging
import re
import uuid
from typing import Any, Dict, Optional

import fitz  # PyMuPDF
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph

from checkpointer import get_checkpointer

from unified_state import AcademicSupervisionState, append_audit
from llm_utils import get_llm as _get_shared_llm

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

VALID_CATEGORIES = [
    "literature_review",
    "development_report",
    "evaluation_report",
]

MAX_CHARS_FOR_LLM = 12_000  # truncate raw text to fit context window

# ---------------------------------------------------------------------------
# LLM — delegated to centralized llm_utils
# ---------------------------------------------------------------------------

def get_llm():
    """Return the shared LLM instance from llm_utils."""
    return _get_shared_llm()


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

METADATA_EXTRACTION_PROMPT = """\
You are an academic document parser. Extract structured metadata from the following
progress report text.

Return ONLY a valid JSON object with these fields (use null if not found):
{{
  "report_title": string or null,
  "student_name": string or null,
  "supervisor_name": string or null,
  "submission_date": string or null,
  "section_headings": [list of strings],
  "word_count_estimate": integer or null,
  "missing_fields": [list of field names that could not be extracted]
}}

Do not include any explanation. Return only the JSON.

REPORT TEXT (first 3000 characters):
{text_preview}
"""

CLASSIFICATION_PROMPT = """\
You are an academic report classifier. Read the following progress report and classify
it into exactly ONE of these three categories:

  - literature_review
  - development_report
  - evaluation_report

Classification rules:

literature_review:
  - Contains citations and bibliography
  - Discusses theory, background, prior work
  - Identifies research gaps
  - Compares existing approaches

development_report:
  - Contains implementation details
  - Discusses system architecture or design
  - Mentions code modules, features built, technical stack
  - Describes technical progress

evaluation_report:
  - Contains experiment results or performance metrics
  - Discusses testing, validation, benchmarks
  - Includes charts, tables, or numerical outcomes
  - Interprets results and discusses limitations

Return ONLY a valid JSON object:
{{
  "category": "<one of the three categories>",
  "confidence": <float between 0.0 and 1.0>,
  "evidence": "<1-2 sentence explanation citing specific report content>"
}}

Do not include any explanation outside the JSON.

REPORT TEXT:
{report_text}
"""

SUMMARIZATION_PROMPTS: Dict[str, str] = {

    "literature_review": """\
You are an academic supervisor assistant. Read the following literature review progress report
and return a structured JSON summary.

Return ONLY valid JSON with these exact fields:
{{
  "papers_read_count": integer (estimate if not stated explicitly),
  "quality_of_insights": "<brief assessment: poor / adequate / good / excellent>",
  "research_gaps_identified": ["list of gaps mentioned or implied"],
  "research_opportunities": ["list of opportunities or future directions identified"],
  "proposed_next_action": "<specific recommended next step for the student>",
  "confidence": <float 0.0 to 1.0 reflecting summary accuracy>
}}

REPORT TEXT:
{report_text}
""",

    "development_report": """\
You are an academic supervisor assistant. Read the following development progress report
and return a structured JSON summary.

Return ONLY valid JSON with these exact fields:
{{
  "features_completed": ["list of features or modules built"],
  "technical_stack_used": ["list of tools, languages, frameworks mentioned"],
  "implementation_progress": "<brief percentage or qualitative assessment>",
  "blockers_or_issues": ["list of blockers, bugs, or open issues mentioned"],
  "proposed_next_action": "<specific recommended next step for the student>",
  "confidence": <float 0.0 to 1.0 reflecting summary accuracy>
}}

REPORT TEXT:
{report_text}
""",

    "evaluation_report": """\
You are an academic supervisor assistant. Read the following evaluation progress report
and return a structured JSON summary.

Return ONLY valid JSON with these exact fields:
{{
  "experiments_conducted": ["list of experiments or tests described"],
  "metrics_or_results": {{"metric_name": "value or description"}},
  "interpretation_of_results": "<brief summary of what results indicate>",
  "limitations": ["list of acknowledged limitations or threats to validity"],
  "proposed_next_action": "<specific recommended next step for the student>",
  "confidence": <float 0.0 to 1.0 reflecting summary accuracy>
}}

REPORT TEXT:
{report_text}
""",
}

# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _safe_parse_json(text: str) -> dict:
    """
    Strip markdown code fences and parse JSON safely.
    Returns an empty dict on failure — never raises.
    """
    text = re.sub(r"```json|```", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


def _get_report_output(state: AcademicSupervisionState) -> dict:
    """
    Safely read the current report_evaluation sub-dict from module_outputs.
    Returns an empty dict if not yet populated — never raises KeyError.
    """
    return (
        (state.get("module_outputs") or {})
        .get("report_evaluation") or {}
    )


def _build_report_update(
    state: AcademicSupervisionState,
    updates: dict,
) -> dict:
    """Merge *updates* into the existing report_evaluation section without"""
    existing_outputs = dict(state.get("module_outputs") or {})
    existing_report  = dict(existing_outputs.get("report_evaluation") or {})
    existing_report.update(updates)
    existing_outputs["report_evaluation"] = existing_report
    return {"module_outputs": existing_outputs}


# ---------------------------------------------------------------------------
# Node 1 — load_pdf_node
# ---------------------------------------------------------------------------

def load_pdf_node(state: AcademicSupervisionState) -> dict:
    """Load and extract text from the progress report PDF using PyMuPDF."""
    pdf_path = state.get("pdf_path")

    if not pdf_path:
        return {
            **_build_report_update(state, {"pdf_load_status": "error", "raw_text": ""}),
            "error": "pdf_path is missing from state",
            "audit_trace": append_audit(state, "load_pdf", {
                "status":  "error",
                "message": "pdf_path not found in state",
            }),
        }

    try:
        doc        = fitz.open(pdf_path)
        pages_text = [page.get_text() for page in doc]
        doc.close()

        full_text   = "\n".join(pages_text).strip()
        total_chars = len(full_text)

        if total_chars < 200:
            raise ValueError(
                f"Extracted text too short ({total_chars} chars). "
                "PDF may be scanned. Add OCR fallback for production."
            )

        truncated_text = full_text[:MAX_CHARS_FOR_LLM]
        was_truncated  = total_chars > MAX_CHARS_FOR_LLM

        logger.info(
            "load_pdf | %d chars from %d pages | truncated=%s",
            total_chars, len(pages_text), was_truncated,
        )

        return {
            **_build_report_update(state, {
                "raw_text":        truncated_text,
                "pdf_load_status": "success",
            }),
            "error": None,
            "audit_trace": append_audit(state, "load_pdf", {
                "pdf_path":      pdf_path,
                "total_chars":   total_chars,
                "was_truncated": was_truncated,
                "pages":         len(pages_text),
                "status":        "success",
            }),
        }

    except Exception as exc:
        logger.error("load_pdf | %s", exc)
        return {
            **_build_report_update(state, {"raw_text": "", "pdf_load_status": "error"}),
            "error": str(exc),
            "audit_trace": append_audit(state, "load_pdf", {
                "status":  "error",
                "message": str(exc),
            }),
        }


# ---------------------------------------------------------------------------
# Node 2 — extract_metadata_node
# ---------------------------------------------------------------------------

def extract_metadata_node(state: AcademicSupervisionState) -> dict:
    """Extract structured metadata from the first 3 000 characters of the report."""
    if state.get("error"):
        return {}

    raw_text = _get_report_output(state).get("raw_text", "")

    if not raw_text:
        return {
            "audit_trace": append_audit(state, "extract_metadata", {
                "status":  "skipped",
                "message": "raw_text is empty",
            })
        }

    prompt   = ChatPromptTemplate.from_template(METADATA_EXTRACTION_PROMPT)
    response = (prompt | get_llm()).invoke({"text_preview": raw_text[:3000]})
    metadata = _safe_parse_json(response.content)

    if not metadata:
        metadata = {
            "report_title":        None,
            "student_name":        None,
            "supervisor_name":     None,
            "submission_date":     None,
            "section_headings":    [],
            "word_count_estimate": None,
            "missing_fields":      ["all — JSON parse failed"],
        }

    # Optional profile enrichment: fill in student name from profile if absent
    student_profile = state.get("student_profile") or {}
    if student_profile.get("name") and not metadata.get("student_name"):
        metadata["student_name"] = student_profile["name"]
        metadata["name_source"]  = "student_profile_fallback"

    logger.info(
        "extract_metadata | title=%s student=%s",
        metadata.get("report_title"), metadata.get("student_name"),
    )

    return {
        **_build_report_update(state, {"metadata": metadata}),
        "audit_trace": append_audit(state, "extract_metadata", {
            "metadata_extracted": metadata,
            "missing_fields":     metadata.get("missing_fields", []),
            "status":             "success",
        }),
    }


# ---------------------------------------------------------------------------
# Node 3 — classify_report_node
# ---------------------------------------------------------------------------

def classify_report_node(state: AcademicSupervisionState) -> dict:
    """Classify the report into one of three academic categories."""
    if state.get("error"):
        return {}

    raw_text = _get_report_output(state).get("raw_text", "")
    if not raw_text:
        return {}

    prompt   = ChatPromptTemplate.from_template(CLASSIFICATION_PROMPT)
    response = (prompt | get_llm()).invoke({"report_text": raw_text})
    result   = _safe_parse_json(response.content)

    category   = result.get("category", "").strip()
    confidence = float(result.get("confidence", 0.0))
    evidence   = result.get("evidence", "No evidence provided.")

    if category not in VALID_CATEGORIES:
        logger.warning(
            "classify_report | invalid category '%s' — defaulting to literature_review",
            category,
        )
        category   = "literature_review"
        confidence = 0.0
        evidence   = "Category was not valid — defaulted."

    logger.info("classify_report | category=%s confidence=%.2f", category, confidence)

    return {
        **_build_report_update(state, {
            "confirmed_category":      category,
            "category_confidence":     confidence,
            "classification_evidence": evidence,
            "human_category_confirmed": False,
        }),
        "audit_trace": append_audit(state, "classify_report", {
            "category":   category,
            "confidence": confidence,
            "evidence":   evidence,
            "status":     "success",
        }),
    }


# ---------------------------------------------------------------------------
# Standardized yes/no parsing (shared by both HITL nodes)
# ---------------------------------------------------------------------------

_YES_WORDS = {
    "yes", "y", "yeah", "yep", "yup", "sure", "ok", "okay",
    "correct", "approve", "approved", "accept", "true", "1",
    "fine", "good", "great", "perfect", "looks good", "looks fine",
}
_NO_WORDS = {
    "no", "n", "nope", "nah", "reject", "wrong", "false", "0",
}


def _parse_confirmation(raw: str) -> bool:
    """
    Parse a human yes/no response. Returns True for approval, False otherwise.
    No-words take priority. Default: False (safer — requires explicit approval).
    """
    cleaned = raw.strip().lower().replace(",", " ").replace(".", " ")
    words = cleaned.split()
    for w in words:
        if w in _NO_WORDS:
            return False
    for w in words:
        if w in _YES_WORDS:
            return True
    # Also check the full string for multi-word matches
    if cleaned in _YES_WORDS:
        return True
    return False


# ---------------------------------------------------------------------------
# Node 4 — human_confirm_category_node  (HITL — Step 1)
# ---------------------------------------------------------------------------

def human_confirm_category_node(state: AcademicSupervisionState) -> dict:
    """Human-in-the-loop: supervisor confirms or overrides the report category."""
    if state.get("error"):
        return {}

    from langgraph.types import interrupt

    report_out = _get_report_output(state)
    metadata   = report_out.get("metadata") or {}

    # Pause graph — frontend receives this payload
    response = interrupt({
        "type":        "confirm_category",
        "for_role":    "student",
        "question":    "Is this report category correct?",
        "report_title": metadata.get("report_title", "N/A"),
        "student_name": metadata.get("student_name", "N/A"),
        "category":     report_out.get("confirmed_category"),
        "confidence":   report_out.get("category_confidence"),
        "evidence":     report_out.get("classification_evidence"),
        "valid_categories": VALID_CATEGORIES,
        "instructions": "Reply with {confirmed: 'yes'} or {confirmed: 'no', override: '<category>'}.",
    })

    # Parse the resumed response
    if isinstance(response, dict):
        raw_confirm = str(response.get("confirmed", "")).strip().lower()
        override    = str(response.get("override", "")).strip()
    else:
        raw_confirm = str(response).strip().lower()
        override    = ""

    confirmed      = _parse_confirmation(raw_confirm)
    final_category = report_out.get("confirmed_category", "")
    category_override = ""

    if not confirmed and override and override in VALID_CATEGORIES:
        category_override = override
        final_category    = override
    elif not confirmed and override:
        logger.warning(
            "human_confirm_category | invalid override '%s' — keeping original", override
        )
        category_override = final_category

    logger.info(
        "human_confirm_category | confirmed=%s final_category=%s",
        confirmed, final_category,
    )

    # Append to a persistent change log so the final completion message
    # can show what corrections the student requested, even across HITL loops.
    prior_log = list(report_out.get("category_change_log") or [])
    if not confirmed and category_override:
        prior_log.append({
            "from": report_out.get("confirmed_category"),
            "to":   category_override,
        })

    return {
        **_build_report_update(state, {
            "confirmed_category":       final_category,
            "human_category_confirmed": confirmed,
            "category_override":        category_override,
            "category_change_log":      prior_log,
        }),
        "audit_trace": append_audit(state, "human_confirm_category", {
            "confirmed":         confirmed,
            "original_category": report_out.get("confirmed_category"),
            "final_category":    final_category,
            "override_provided": bool(category_override),
            "status":            "confirmed" if confirmed else "overridden",
        }),
    }


# ---------------------------------------------------------------------------
# Node 5 — summarize_report_node
# ---------------------------------------------------------------------------

def summarize_report_node(state: AcademicSupervisionState) -> dict:
    """Generate a structured summary tailored to the confirmed report category."""
    if state.get("error"):
        return {}

    report_out = _get_report_output(state)
    category   = report_out.get("confirmed_category", "")
    raw_text   = report_out.get("raw_text", "")

    if not category or not raw_text:
        return {
            "audit_trace": append_audit(state, "summarize_report", {
                "status":  "skipped",
                "message": "confirmed_category or raw_text missing",
            })
        }

    if category not in SUMMARIZATION_PROMPTS:
        raise ValueError(f"No summarization prompt for category: {category}")

    # If this is a re-summarization loop (student rejected previous summary
    # and provided correction notes), prepend those notes to the report_text
    # so the LLM can integrate them into the new summary.
    #
    # Sources in priority order:
    #   1. DB side-channel (report_change_log) written by the approval panel
    #      at the moment of rejection. This is authoritative because it is
    #      immune to LangGraph state-replay quirks in nested-subgraph HITLs.
    #   2. state[module_outputs][report_evaluation][summary_notes] — legacy
    #      path via graph state. Retained as a fallback.
    correction_notes_list: list[str] = []
    try:
        thread_id = state.get("thread_id") or ""
        if thread_id:
            from database import AcademicDB  # local import to avoid module-load cycle
            _db = AcademicDB("./academic_supervision.db")
            if hasattr(_db, "get_report_change_log"):
                entries = _db.get_report_change_log(thread_id)
                correction_notes_list = [
                    e.get("detail", "").strip()
                    for e in entries
                    if e.get("kind") == "summary" and e.get("detail")
                ]
    except Exception as _e:
        logger.warning("summarize_report | DB change-log fetch failed: %s", _e)

    state_notes = (report_out.get("summary_notes") or "").strip()
    if state_notes and state_notes not in correction_notes_list:
        correction_notes_list.append(state_notes)

    correction_notes = "\n".join(f"- {n}" for n in correction_notes_list).strip()

    report_text_for_prompt = raw_text
    if correction_notes:
        report_text_for_prompt = (
            f"### STUDENT CORRECTION NOTES (apply strictly when re-summarizing; "
            f"update numeric values, fix errors, incorporate each instruction):\n"
            f"{correction_notes}\n\n"
            f"### REPORT TEXT:\n{raw_text}"
        )
        logger.info(
            "summarize_report | applying %d correction note(s): %s",
            len(correction_notes_list), correction_notes[:200],
        )

    prompt   = ChatPromptTemplate.from_template(SUMMARIZATION_PROMPTS[category])
    response = (prompt | get_llm()).invoke({"report_text": report_text_for_prompt})
    summary  = _safe_parse_json(response.content)

    if not summary:
        summary = {
            "error":        "JSON parse failed",
            "raw_response": response.content[:500],
        }

    confidence = float(summary.pop("confidence", 0.0))

    logger.info(
        "summarize_report | category=%s confidence=%.2f applied_notes=%s",
        category, confidence, bool(correction_notes),
    )

    return {
        **_build_report_update(state, {
            "confirmed_summary":       summary,
            "summary_confidence":      confidence,
            "human_summary_confirmed": False,
            # Clear the notes after applying them so next iteration starts fresh
            "summary_notes":           "",
        }),
        "audit_trace": append_audit(state, "summarize_report", {
            "category":          category,
            "summary_generated": True,
            "confidence":        confidence,
            "summary_keys":      list(summary.keys()),
            "notes_applied":     bool(correction_notes),
            "status":            "success",
        }),
    }


# ---------------------------------------------------------------------------
# Node 6 — human_confirm_summary_node  (HITL — Step 2)
# ---------------------------------------------------------------------------

def human_confirm_summary_node(state: AcademicSupervisionState) -> dict:
    """Human-in-the-loop: supervisor confirms or flags the generated summary."""
    if state.get("error"):
        return {}

    from langgraph.types import interrupt

    report_out = _get_report_output(state)

    # Pause graph — frontend receives this payload
    response = interrupt({
        "type":       "confirm_summary",
        "for_role":   "student",
        "question":   "Is this summary accurate?",
        "category":   report_out.get("confirmed_category"),
        "confidence": report_out.get("summary_confidence"),
        "summary":    report_out.get("confirmed_summary", {}),
        "instructions": "Reply with {confirmed: 'yes'} or {confirmed: 'no', notes: '...'}.",
    })

    # Parse the resumed response
    if isinstance(response, dict):
        raw_confirm = str(response.get("confirmed", "")).strip().lower()
        notes       = str(response.get("notes", "")).strip()
    else:
        raw_confirm = str(response).strip().lower()
        notes       = ""

    confirmed = _parse_confirmation(raw_confirm)

    if not confirmed and not notes:
        logger.info("human_confirm_summary | rejected — no notes provided")

    logger.info("human_confirm_summary | confirmed=%s", confirmed)

    # Append rejection notes to a persistent change log so the final
    # completion summary can enumerate every correction the student asked for,
    # even after summary_notes itself gets consumed/cleared by the re-summarize
    # loop.
    prior_log = list(report_out.get("summary_change_log") or [])
    print(f"[report_evaluation] human_confirm_summary | confirmed={confirmed} "
          f"notes={notes!r} prior_log_len={len(prior_log)}")
    if not confirmed and notes:
        prior_log.append(notes)
        print(f"[report_evaluation] human_confirm_summary | appended note; "
              f"new_log_len={len(prior_log)}")

    return {
        **_build_report_update(state, {
            "human_summary_confirmed": confirmed,
            "summary_notes":           notes,
            "summary_change_log":      prior_log,
        }),
        "audit_trace": append_audit(state, "human_confirm_summary", {
            "confirmed": confirmed,
            "notes":     notes,
            "status":    "confirmed" if confirmed else "rejected",
        }),
    }


# ---------------------------------------------------------------------------
# Node 7 — finalize_report_node
# ---------------------------------------------------------------------------

def finalize_report_node(state: AcademicSupervisionState) -> dict:
    """Seal the report_evaluation output with completion metadata."""
    report_out = _get_report_output(state)

    logger.info(
        "finalize_report | category=%s cat_approved=%s sum_approved=%s",
        report_out.get("confirmed_category"),
        report_out.get("human_category_confirmed"),
        report_out.get("human_summary_confirmed"),
    )

    # ── Deliver the approved summary to the professor's inbox ──────────────
    # Only deliver when the student actually confirmed the summary; rejected
    # summaries should not reach the professor.
    try:
        if report_out.get("human_summary_confirmed"):
            student_id   = state.get("student_id")
            thread_id    = state.get("thread_id") or ""
            professor_id = state.get("professor_id")
            metadata     = report_out.get("metadata") or {}
            summary_obj  = report_out.get("confirmed_summary") or {}
            if isinstance(summary_obj, dict):
                final_summary_text = (
                    summary_obj.get("crux")
                    or summary_obj.get("overview")
                    or summary_obj.get("summary")
                    or json.dumps(summary_obj)[:4000]
                )
            else:
                final_summary_text = str(summary_obj)[:4000]

            report_id = f"RPT-{thread_id[:8]}" if thread_id else f"RPT-{student_id}"

            # Resolve professor_id from DB if not on state
            try:
                from database import AcademicDB  # local import to avoid cycle
                _db = AcademicDB("./academic_supervision.db")
                if not professor_id and student_id:
                    stu = _db.get_student(student_id) if hasattr(_db, "get_student") else None
                    if stu:
                        professor_id = stu.get("professor_id")
                if student_id and professor_id:
                    _db.enqueue_professor_report(
                        report_id=report_id,
                        student_id=int(student_id),
                        professor_id=int(professor_id),
                        report_title=metadata.get("report_title", "Progress Report"),
                        category=report_out.get("confirmed_category", ""),
                        final_summary=final_summary_text,
                        summary_json=json.dumps(summary_obj) if isinstance(summary_obj, dict) else "",
                    )
                    logger.info("finalize_report | enqueued to professor_report_inbox prof=%s", professor_id)
            except Exception as _e:
                logger.warning("finalize_report | inbox enqueue failed: %s", _e)
    except Exception as _e:
        logger.warning("finalize_report | post-finalize step error: %s", _e)

    return {
        **_build_report_update(state, {
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "thread_id":    state.get("thread_id"),
            "student_id":   state.get("student_id"),
            "pdf_path":     state.get("pdf_path"),
        }),
        "audit_trace": append_audit(state, "finalize_report", {
            "confirmed_category":      report_out.get("confirmed_category"),
            "category_human_approved": report_out.get("human_category_confirmed"),
            "summary_human_approved":  report_out.get("human_summary_confirmed"),
            "status":                  "complete",
        }),
    }


# ---------------------------------------------------------------------------
# Graph factory
# ---------------------------------------------------------------------------

def _route_after_category_confirm(state: AcademicSupervisionState) -> str:
    """If student rejected the category without a valid override, re-classify.
    Otherwise proceed to summarize."""
    rep_out = _get_report_output(state)
    if rep_out.get("human_category_confirmed"):
        return "summarize_report"
    # Rejected. If an override was provided and it's valid, we already
    # applied it in the node and treat that as acceptance of the new category.
    if rep_out.get("category_override"):
        return "summarize_report"
    # No usable confirmation → redo classification
    return "classify_report"


def _route_after_summary_confirm(state: AcademicSupervisionState) -> str:
    """If student rejected the summary, loop back to regenerate using
    correction notes. Otherwise finalize."""
    rep_out = _get_report_output(state)
    confirmed = rep_out.get("human_summary_confirmed")
    log_len = len(rep_out.get("summary_change_log") or [])
    print(f"[report_evaluation] _route_after_summary_confirm | "
          f"confirmed={confirmed} log_len={log_len}")
    if confirmed:
        return "finalize_report"
    return "summarize_report"


def build_report_evaluation_graph() -> StateGraph:
    """Construct and compile the Module 2 LangGraph workflow."""
    graph = StateGraph(AcademicSupervisionState)

    graph.add_node("load_pdf",               load_pdf_node)
    graph.add_node("extract_metadata",       extract_metadata_node)
    graph.add_node("classify_report",        classify_report_node)
    graph.add_node("human_confirm_category", human_confirm_category_node)
    graph.add_node("summarize_report",       summarize_report_node)
    graph.add_node("human_confirm_summary",  human_confirm_summary_node)
    graph.add_node("finalize_report",        finalize_report_node)

    graph.set_entry_point("load_pdf")
    graph.add_edge("load_pdf",               "extract_metadata")
    graph.add_edge("extract_metadata",       "classify_report")
    graph.add_edge("classify_report",        "human_confirm_category")
    # Category HITL: re-classify if rejected (and no valid override), else summarize
    graph.add_conditional_edges(
        "human_confirm_category",
        _route_after_category_confirm,
        {
            "summarize_report": "summarize_report",
            "classify_report":  "classify_report",
        },
    )
    graph.add_edge("summarize_report",       "human_confirm_summary")
    # Summary HITL: re-summarize if rejected with notes, else finalize
    graph.add_conditional_edges(
        "human_confirm_summary",
        _route_after_summary_confirm,
        {
            "finalize_report":   "finalize_report",
            "summarize_report":  "summarize_report",
        },
    )
    graph.add_edge("finalize_report",        END)

    return graph.compile(checkpointer=get_checkpointer())


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def evaluate_progress_report(
    pdf_path:       str,
    graph:          StateGraph,
    student_id:     Optional[int] = None,
    professor_id:   Optional[int] = None,
    existing_state: Optional[AcademicSupervisionState] = None,
    thread_id:      Optional[str] = None,
) -> AcademicSupervisionState:
    """Run the full report evaluation pipeline against a PDF file."""
    if existing_state is not None:
        state = dict(existing_state)
        state["pdf_path"] = pdf_path
        module_outputs    = dict(state.get("module_outputs") or {})
        module_outputs.setdefault("report_evaluation", None)
        state["module_outputs"] = module_outputs
    else:
        from unified_state import create_initial_state
        state = create_initial_state(
            pdf_path     = pdf_path,
            student_id   = student_id,
            professor_id = professor_id,
        )

    # Parent state thread_id is retained for cross-module coherence, but the
    # SUB-GRAPH checkpointer uses its own distinct thread_id so it doesn't
    # collide with the parent main-graph thread.
    parent_thread = state.get("thread_id") or str(uuid.uuid4())[:8]
    state["thread_id"] = parent_thread
    sub_thread = thread_id or f"{parent_thread}::report"

    logger.info(
        "evaluate_progress_report | parent_thread=%s sub_thread=%s student=%s pdf=%s",
        parent_thread, sub_thread, state.get("student_id"), pdf_path,
    )

    config = {"configurable": {"thread_id": sub_thread}}

    # If the sub-graph thread is already paused at an interrupt (re-entry
    # after a main-graph resume), skip re-invoking with fresh state —
    # the caller will drive the sub-graph forward with Command(resume=...).
    already_paused = False
    try:
        snap = graph.get_state(config)
        if snap and getattr(snap, "tasks", None):
            for t in snap.tasks:
                if getattr(t, "interrupts", None):
                    already_paused = True
                    break
    except Exception:
        pass

    if already_paused:
        result = {}
        logger.info(
            "evaluate_progress_report | sub_thread=%s already paused; skipping re-seed",
            sub_thread,
        )
    else:
        result = graph.invoke(state, config=config)

    # ── Check for HITL interrupts ────────────────────────────────────────
    # When the sub-graph hits interrupt(), invoke() returns the partial
    # state up to that point. We check graph.get_state() for pending
    # interrupts and attach them to the result so the caller can detect
    # and propagate them.
    try:
        snapshot = graph.get_state(config)
        if snapshot and hasattr(snapshot, "tasks"):
            pending_interrupts = []
            for task in snapshot.tasks:
                if hasattr(task, "interrupts") and task.interrupts:
                    pending_interrupts.extend(task.interrupts)
            if pending_interrupts:
                result = dict(result) if not isinstance(result, dict) else result
                result["__interrupt__"] = pending_interrupts
                logger.info(
                    "evaluate_progress_report | sub-graph interrupted with %d interrupt(s)",
                    len(pending_interrupts),
                )
    except Exception as exc:
        logger.warning("evaluate_progress_report | interrupt check failed: %s", exc)

    return result
