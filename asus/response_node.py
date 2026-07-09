"""Final response composer for the ASuS LangGraph workflow."""

from __future__ import annotations

import json
import logging
from typing import Optional

from unified_state import AcademicSupervisionState, append_audit

logger = logging.getLogger(__name__)


def response_node(state: AcademicSupervisionState) -> dict:
    """Generate a human-readable final_answer from whatever module ran."""
    next_module    = state.get("next_module", "general")
    module_outputs = state.get("module_outputs") or {}
    error          = state.get("error")
    user_query     = state.get("query") or state.get("message_text") or ""

    # ── Error path ───────────────────────────────────────────────────────────
    if error:
        final_answer = (
            f"An error occurred while processing your request: {error}. "
            "Please try again or contact your supervisor for assistance."
        )
        return {
            "final_answer": final_answer,
            "audit_trace": append_audit(state, "response_generated", {
                "source": "error",
                "error":  error,
            }),
        }

    # ── Module-specific response generation ──────────────────────────────────
    final_answer = _generate_module_response(next_module, module_outputs, state)

    logger.info(
        "response_node | module=%s answer_length=%d",
        next_module, len(final_answer),
    )

    return {
        "final_answer": final_answer,
        "audit_trace": append_audit(state, "response_generated", {
            "source":        next_module,
            "answer_length": len(final_answer),
        }),
    }


def _generate_module_response(
    next_module: str,
    module_outputs: dict,
    state: AcademicSupervisionState,
) -> str:
    """
    Dispatch to the correct response builder based on which module ran.
    Returns a fallback string if the module or its data is missing.
    """
    try:
        if next_module == "matching":
            return _matching_response(module_outputs)
        elif next_module == "report":
            return _report_response(module_outputs)
        elif next_module == "request":
            return _request_response(module_outputs)
        elif next_module == "roadmap":
            return _roadmap_response(module_outputs)
        elif next_module == "risk":
            return _risk_response(module_outputs, state)
        elif next_module == "professor_dashboard":
            return _professor_dashboard_response(module_outputs, state)
        elif next_module == "pending_approval":
            return _pending_approval_response(state)
        elif next_module == "prompt_topic":
            return _prompt_topic_response(state)
        elif next_module == "general":
            return _general_response(state)
        else:
            return f"Your request was processed (module: {next_module}). Please review the results."
    except Exception as exc:
        logger.warning("response_node | failed to build response: %s", exc)
        return "Your request has been processed. Please review the detailed results in the module outputs."


# ---------------------------------------------------------------------------
# Per-module response builders
# ---------------------------------------------------------------------------

def _matching_response(module_outputs: dict) -> str:
    matching = module_outputs.get("matching") or {}
    top_matches = matching.get("top_matches") or []

    if not top_matches:
        return "No matching professors were found for your query. Try broadening your research area description."

    lines = [f"Found {len(top_matches)} matching professor(s) for your research interest:\n"]
    for i, match in enumerate(top_matches[:5], 1):
        name  = match.get("professor_name", "Unknown")
        dept  = match.get("department", "N/A")
        areas = match.get("research_areas", "N/A")
        score = match.get("similarity_score", 0.0)
        lines.append(
            f"  {i}. {name} — {dept} (relevance: {score:.0%})\n"
            f"     Research areas: {areas}"
        )

    lines.append("\nReview the matches above and reach out to your preferred supervisor.")
    return "\n".join(lines)


def _report_response(module_outputs: dict) -> str:
    report = module_outputs.get("report_evaluation") or {}

    category   = report.get("confirmed_category", "unknown")
    confidence = report.get("category_confidence")
    summary    = report.get("confirmed_summary") or {}
    cat_approved = report.get("human_category_confirmed")
    sum_approved = report.get("human_summary_confirmed")
    pdf_status   = report.get("pdf_load_status")

    if pdf_status == "error":
        return "The progress report could not be loaded. Please check the file and try again."

    parts = [f"Your progress report has been evaluated as a '{category}' report."]

    if confidence is not None:
        parts.append(f"Classification confidence: {confidence:.0%}.")

    if summary:
        next_action = summary.get("proposed_next_action")
        if next_action:
            parts.append(f"Recommended next step: {next_action}")

    status_parts = []
    if cat_approved is not None:
        status_parts.append(f"category {'approved' if cat_approved else 'pending review'}")
    if sum_approved is not None:
        status_parts.append(f"summary {'approved' if sum_approved else 'pending review'}")
    if status_parts:
        parts.append(f"Status: {', '.join(status_parts)}.")

    return " ".join(parts)


def _request_response(module_outputs: dict) -> str:
    request = module_outputs.get("request_analysis") or {}

    if not request.get("request_detected"):
        return "No actionable request was detected in your message. Feel free to ask if you need help with anything."

    req_type = request.get("request_type", "unknown")
    parts = []

    if req_type == "technical":
        suggestion = request.get("suggestion_text", "")
        if suggestion:
            parts.append(f"Here are some suggestions for your technical issue:\n\n{suggestion}")
        resolved = request.get("resolved")
        if resolved is True:
            parts.append("\nGlad the issue is resolved!")
        elif resolved is False:
            parts.append("\nA request has been escalated to your professor for further assistance.")
        if not parts:
            parts.append("Your technical request has been recorded and is being reviewed.")

    elif req_type == "operational":
        priority = request.get("priority", "medium")
        parts.append(f"Your operational request has been classified as '{priority}' priority.")
        if request.get("professor_request_created"):
            req_id = request.get("request_id", "N/A")
            parts.append(f"A request (ID: {req_id}) has been created for your professor.")
            if request.get("email_status"):
                parts.append("A notification email has been sent.")
        else:
            parts.append("Your request has been logged for review.")

    return " ".join(parts) if parts else "Your request has been processed."


def _roadmap_response(module_outputs: dict) -> str:
    roadmap_out = module_outputs.get("roadmap") or {}
    roadmap     = roadmap_out.get("roadmap") or {}

    if not roadmap:
        return "The roadmap generation process has started but no roadmap is available yet."

    objective = roadmap.get("objective", "N/A")
    phases    = roadmap.get("phases") or []
    duration  = roadmap.get("total_duration_weeks", "N/A")
    version   = roadmap_out.get("roadmap_version", 1)
    score     = roadmap_out.get("judge_score", 0.0)
    approved  = roadmap_out.get("human_approved", False)

    parts = [
        f"Research Roadmap (v{version}, quality score: {score:.0%}):",
        f"Objective: {objective}",
        f"Total duration: {duration} weeks across {len(phases)} phase(s).",
    ]

    for phase in phases[:5]:
        name     = phase.get("phase_name", "Unnamed")
        weeks    = phase.get("duration_weeks", "?")
        parts.append(f"  - {name} ({weeks} weeks)")

    next_step = roadmap.get("next_step_recommendation")
    if next_step:
        parts.append(f"\nRecommended next step: {next_step}")

    if approved:
        parts.append("\nThis roadmap has been approved by your supervisor.")
    else:
        parts.append("\nThis roadmap is pending supervisor approval.")

    return "\n".join(parts)


def _risk_response(module_outputs: dict, state: AcademicSupervisionState) -> str:
    risk_out   = module_outputs.get("risk_assessment") or {}
    risk_level = state.get("risk_level") or risk_out.get("risk_level", "unknown")
    score      = risk_out.get("raw_risk_score")
    reason     = risk_out.get("risk_reason")
    flags      = state.get("flags") or risk_out.get("risk_flags") or []

    parts = [f"Risk Assessment Result: {risk_level.upper()} risk"]
    if score is not None:
        parts[0] += f" (score: {score:.2f})"
    parts[0] += "."

    if reason:
        parts.append(reason)

    if flags:
        parts.append(f"Active flags: {', '.join(flags[:5])}")

    return " ".join(parts)


def _general_response(state: AcademicSupervisionState) -> str:
    """Generate a context-aware conversational response for the active student."""
    user_query = (state.get("query") or state.get("message_text") or "").strip()

    # If there's no user input, return the standard greeting
    if not user_query:
        return (
            "Hello! I'm your academic supervision assistant. "
            "I can help you with finding a supervisor, evaluating progress reports, "
            "handling requests, generating research roadmaps, or assessing student risk. "
            "How can I assist you today?"
        )

    # ── Build context from state ──────────────────────────────────────────
    context_parts = []

    # Student profile
    profile = state.get("student_profile") or {}
    if profile:
        context_parts.append(
            f"Student: {profile.get('name','Unknown')}, "
            f"{profile.get('degree','')}, Year {profile.get('year','')}, "
            f"Research: {profile.get('research_interest','N/A')}"
        )

    # Supervision info
    sup_status = state.get("supervision_status", "")
    if sup_status:
        context_parts.append(f"Supervision status: {sup_status}")

    professor_id = state.get("professor_id")
    if professor_id:
        context_parts.append(f"Assigned professor ID: {professor_id}")

    # Roadmap info
    mo = state.get("module_outputs") or {}
    roadmap_out = mo.get("roadmap") or {}
    roadmap = roadmap_out.get("roadmap") or {}
    if roadmap:
        phases = roadmap.get("phases") or []
        phase_names = [p.get("phase_name", "Unknown") for p in phases[:6]]
        context_parts.append(
            f"Approved roadmap: {roadmap.get('objective', 'N/A')}, "
            f"Phases: {', '.join(phase_names)}"
        )

    # Recent chat history (last few turns)
    chat_history = state.get("chat_history") or []
    if chat_history:
        recent = chat_history[-6:]
        chat_lines = []
        for m in recent:
            r = m.get("role", "unknown").capitalize()
            c = m.get("content", "")[:150]
            chat_lines.append(f"  {r}: {c}")
        context_parts.append("Recent conversation:\n" + "\n".join(chat_lines))

    context_str = "\n".join(context_parts) if context_parts else "No additional context available."

    # ── Use LLM if available ──────────────────────────────────────────────
    try:
        from llm_utils import get_llm
        llm = get_llm()
        prompt = (
            "You are an academic supervision assistant helping a student who already "
            "has an assigned supervisor and an approved roadmap. Respond helpfully and "
            "specifically to their message, using the context below.\n\n"
            "RULES:\n"
            "- Be conversational and warm, not generic.\n"
            "- Reference their specific situation (supervisor, roadmap, research topic) "
            "when relevant.\n"
            "- If they share an update, acknowledge it with encouragement.\n"
            "- If they ask a question, answer it thoughtfully.\n"
            "- Keep your response concise (2-4 sentences).\n\n"
            f"=== CONTEXT ===\n{context_str}\n\n"
            f"=== STUDENT MESSAGE ===\n{user_query}\n\n"
            "Respond now:"
        )
        response = llm.invoke(prompt)
        return response.content.strip()
    except Exception as exc:
        logger.warning("_general_response: LLM failed (%s), using fallback", exc)

    # Fallback: at least acknowledge what they said
    return (
        "Thank you for your message. I'm here to help with your academic supervision — "
        "whether that's progress reports, requests, or general questions about your research. "
        "How can I assist you today?"
    )


def _professor_dashboard_response(module_outputs: dict, state: AcademicSupervisionState) -> str:
    """Build a summary response for the professor dashboard."""
    parts = ["📊 Dashboard Summary:"]

    # Risk assessment
    risk_out   = module_outputs.get("risk_assessment") or {}
    risk_level = state.get("risk_level") or risk_out.get("risk_level")
    if risk_level:
        parts.append(f"Risk Level: {risk_level.upper()}")
        reason = risk_out.get("risk_reason")
        if reason:
            parts.append(f"  → {reason}")
        flags = state.get("flags") or risk_out.get("risk_flags") or []
        if flags:
            parts.append(f"  Flags: {', '.join(flags[:5])}")

    # Open requests
    open_req = module_outputs.get("open_requests") or {}
    total    = open_req.get("total_count", 0)
    high     = open_req.get("high_priority", 0)
    if total:
        parts.append(f"Open Requests: {total} total ({high} high-priority)")

    # Chat summary
    chat_sum = module_outputs.get("chat_summary") or {}
    summary  = chat_sum.get("summary_text")
    if summary:
        parts.append(f"Chat Summary: {summary}")
        topics = chat_sum.get("key_topics") or []
        if topics:
            parts.append(f"  Key topics: {', '.join(topics[:5])}")
        issues = chat_sum.get("open_issues") or []
        if issues:
            parts.append(f"  Open issues: {', '.join(issues[:3])}")

    if len(parts) == 1:
        parts.append("No detailed data available yet. Run risk assessment or wait for student activity.")

    return "\n".join(parts)


def _pending_approval_response(state: AcademicSupervisionState) -> str:
    """Response for students in 'pending' approval state."""
    approved = bool(state.get("matching_approved"))
    if approved:
        return (
            "Great news! Your supervisor match has been approved. "
            "Your personalised research roadmap is now being generated."
        )
    return (
        "Your supervisor match request has been submitted and is awaiting "
        "professor approval. You will be notified once confirmed, after which "
        "your personalised research roadmap will be generated automatically."
    )


def _prompt_topic_response(state: AcademicSupervisionState) -> str:
    """Response when the student hasn't provided a topic yet or topic was received."""
    user_input = (state.get("query") or state.get("message_text") or "").strip()
    if not user_input:
        return (
            "Welcome! To find you the best supervisor, please share your "
            "research area or topic of interest.\n\n"
            "Example: 'I want to work on deep learning for medical imaging.'"
        )
    return (
        "Thank you! Your research interest has been received. "
        "The matching engine is now identifying the best-fit supervisor for you."
    )
