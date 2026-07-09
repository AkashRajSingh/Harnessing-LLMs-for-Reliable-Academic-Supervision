"""ASuS LangGraph orchestration: session gate, intent routing, lifecycle transitions."""

from __future__ import annotations

import datetime
import logging
import uuid
from typing import Optional

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph

from checkpointer import get_checkpointer

from unified_state import AcademicSupervisionState, append_audit, create_initial_state
from llm_utils import get_llm
from matching import build_default_matching_node
from report_evaluation import build_report_evaluation_graph, evaluate_progress_report
from request_analysis import request_analysis_node
from roadmap import run_roadmap_workflow
from risk_assessment import build_risk_assessment_graph, assess_student_risk
from chat_summary import chat_summary_node
from response_node import response_node

try:
    from database import AcademicDB
except ImportError:
    AcademicDB = None  # type: ignore

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
load_dotenv(override=True)

_ACTIVE_CHAT_INTENTS = {"report", "request", "general"}

_STUDENT_INTENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an intent classifier for an academic supervision system. "
        "The student already has an approved supervisor and roadmap. "
        "Classify their message into EXACTLY ONE of:\n\n"
        "  report   — student is submitting or discussing a progress report PDF\n"
        "  request  — student has a technical or operational problem or ask\n"
        "  general  — questions, updates, greetings, or anything else\n\n"
        "Return ONLY the single category word. No punctuation."
    )),
    ("human", "Student message: {user_input}"),
])


# ===========================================================================
# Session gate
# ===========================================================================

def session_gate_node(state: AcademicSupervisionState) -> dict:
    role   = (state.get("role") or "").strip().lower()
    status = (state.get("supervision_status") or "unmatched").strip().lower()

    if role == "professor":
        routing = "professor_dashboard"
    elif role == "student":
        routing = {
            "unmatched": "prompt_topic",
            "pending":   "pending_approval",
            "matched":   "roadmap",
            "active":    "student_intent_router",
        }.get(status, "response")
    else:
        logger.warning("session_gate: unknown role '%s'", role)
        routing = "response"

    logger.info("session_gate | role=%s status=%s → %s", role, status, routing)
    return {
        "next_module": routing,
        "audit_trace": append_audit(state, "session_gate", {
            "role": role, "supervision_status": status, "routing": routing,
        }),
    }


# ===========================================================================
# Student lifecycle nodes
# ===========================================================================

def prompt_topic_node(state: AcademicSupervisionState) -> dict:
    user_input = (state.get("query") or state.get("message_text") or "").strip()
    if not user_input:
        return {
            "next_module":  "prompt_topic",
            "final_answer": (
                "Welcome! To find you the best supervisor, please share your "
                "research area or topic of interest.\n\n"
                "Example: 'I want to work on deep learning for medical imaging.'"
            ),
            "audit_trace": append_audit(state, "prompt_topic", {"status": "awaiting_input"}),
        }
    return {
        "next_module": "matching",
        "audit_trace": append_audit(state, "prompt_topic", {
            "status": "topic_received", "topic_preview": user_input[:120],
        }),
    }


def pending_approval_node(state: AcademicSupervisionState) -> dict:
    approved = bool(state.get("matching_approved"))
    if approved:
        return {
            "next_module":        "roadmap",
            "supervision_status": "matched",
            "audit_trace": append_audit(state, "pending_approval",
                                        {"status": "approved_routing_to_roadmap"}),
        }
    return {
        "next_module":  "response",
        "final_answer": (
            "Your supervisor match request has been submitted and is awaiting "
            "professor approval. You will be notified once confirmed, after which "
            "your personalised research roadmap will be generated automatically."
        ),
        "audit_trace": append_audit(state, "pending_approval", {"status": "waiting"}),
    }


def student_intent_router_node(state: AcademicSupervisionState) -> dict:
    user_input = (state.get("query") or state.get("message_text") or "").strip()
    if not user_input:
        return {
            "next_module": "general",
            "audit_trace": append_audit(state, "student_intent_router",
                                        {"intent": "general", "reason": "empty_input"}),
        }
    try:
        response = (_STUDENT_INTENT_PROMPT | get_llm()).invoke({"user_input": user_input})
        raw      = response.content.strip().lower()
        intent   = raw if raw in _ACTIVE_CHAT_INTENTS else "general"
    except Exception as exc:
        logger.error("student_intent_router: LLM failed (%s) → general", exc)
        intent = "general"

    logger.info("student_intent_router | '%s' → %s", user_input[:80], intent)
    return {
        "next_module": intent,
        "audit_trace": append_audit(state, "student_intent_router",
                                    {"intent": intent, "user_input_preview": user_input[:120]}),
    }


# ===========================================================================
# Professor dashboard
# ===========================================================================

def _build_professor_dashboard(risk_subgraph):

    def professor_dashboard_node(state: AcademicSupervisionState) -> dict:
        working = dict(state)

        # 1. Risk assessment
        try:
            risk_result = assess_student_risk(graph=risk_subgraph, existing_state=working)
            working = dict(risk_result)
        except Exception as exc:
            logger.error("professor_dashboard | risk failed: %s", exc)

        # 2. Open requests from state
        req_out   = (working.get("module_outputs") or {}).get("request_analysis") or {}
        open_list: list[dict] = []
        if req_out.get("request_detected") and not req_out.get("resolved"):
            open_list.append({
                "request_id":   req_out.get("request_id"),
                "type":         req_out.get("request_type"),
                "priority":     req_out.get("priority"),
                "text":         (working.get("message_text") or "")[:200],
                "email_status": req_out.get("email_status"),
                "created_at":   datetime.datetime.now(datetime.timezone.utc).isoformat(),
            })

        existing_mo = dict(working.get("module_outputs") or {})
        existing_mo["open_requests"] = {
            "open_requests": open_list,
            "total_count":   len(open_list),
            "high_priority": sum(1 for r in open_list if r.get("priority") == "high"),
            "generated_at":  datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        working["module_outputs"] = existing_mo

        # 3. Chat summary
        try:
            summary_update = chat_summary_node(working)
            if "module_outputs" in summary_update:
                working["module_outputs"] = summary_update["module_outputs"]
            if "audit_trace" in summary_update:
                working["audit_trace"] = summary_update["audit_trace"]
        except Exception as exc:
            logger.error("professor_dashboard | chat_summary failed: %s", exc)

        return {
            "module_outputs": working.get("module_outputs"),
            "risk_level":     working.get("risk_level"),
            "flags":          working.get("flags"),
            "decision":       working.get("decision"),
            "next_module":    "professor_dashboard",
            "audit_trace": append_audit(working, "professor_dashboard_complete", {
                "professor_id":  state.get("professor_id"),
                "student_id":    state.get("student_id"),
                "risk_level":    working.get("risk_level"),
                "open_requests": len(open_list),
                "chat_messages": len(state.get("chat_history") or []),
            }),
        }

    return professor_dashboard_node


# ===========================================================================
# Module adapters
# ===========================================================================

def _build_matching_adapter(csv_path: str = "professors.csv"):
    matching_fn, matching_resources = build_default_matching_node(csv_path=csv_path)

    def matching_node(state: AcademicSupervisionState) -> dict:
        result = matching_fn(state)

        # ── Extract matching results for logging — do NOT advance lifecycle ──
        # The UI layer (app.py) controls when status changes to "pending".
        # The matching node only produces the ranked professor list.
        mo = result.get("module_outputs") or {}
        matching_out = mo.get("matching") or {}
        top_matches = matching_out.get("matched_professors") or matching_out.get("top_matches") or []

        if top_matches:
            # Promote professor_id from top match to top-level state for
            # downstream nodes to reference, but do NOT change supervision_status.
            # Status remains "unmatched" until the UI saves the pool and
            # auto-applies to the top professor.
            matched_pid = top_matches[0].get("professor_id")
            if matched_pid is not None:
                result["professor_id"] = int(matched_pid)
                logger.info(
                    "matching_adapter | promoted professor_id=%d from top match '%s'",
                    matched_pid, top_matches[0].get("professor_name", "?"),
                )
        else:
            # No matches found — keep student as "unmatched" so they can retry
            result["supervision_status"] = "unmatched"
            logger.warning("matching_adapter | no matches found — keeping status=unmatched")

        return result

    return matching_node, matching_resources


def _build_report_adapter():
    report_subgraph = build_report_evaluation_graph()

    def report_node(state: AcademicSupervisionState) -> dict:
        """Run the report evaluation sub-graph with HITL interrupts."""
        from langgraph.types import interrupt, Command

        pdf_path = state.get("pdf_path")
        if not pdf_path:
            logger.warning("report_node: pdf_path not in state — skipping")
            return {"audit_trace": append_audit(state, "report_node_skipped",
                                                {"reason": "pdf_path missing"})}

        parent_thread = state.get("thread_id") or "main"
        sub_thread = f"{parent_thread}::report"
        sub_config = {"configurable": {"thread_id": sub_thread}}

        # First invocation — seeds the sub-graph for this thread.
        final = evaluate_progress_report(
            pdf_path=pdf_path, graph=report_subgraph,
            existing_state=state, thread_id=sub_thread,
        )

        # Drain HITL interrupts one at a time.
        guard = 0
        while True:
            guard += 1
            if guard > 5:
                logger.error("report_node: interrupt loop exceeded 5 iterations")
                break
            sub_interrupts = final.get("__interrupt__")
            if not sub_interrupts:
                break
            intr0 = sub_interrupts[0]
            intr_val = intr0.value if hasattr(intr0, "value") else intr0
            if not isinstance(intr_val, dict):
                break
            # Pause MAIN graph. On main re-entry, this returns the cached
            # response and we continue the sub-graph with it.
            response = interrupt(intr_val)
            final = report_subgraph.invoke(
                Command(resume=response), config=sub_config)

        return {
            "module_outputs": final.get("module_outputs"),
            "audit_trace":    final.get("audit_trace"),
        }

    return report_node


def request_node(state: AcademicSupervisionState) -> dict:
    return request_analysis_node(state)


def general_with_request_detection_node(state: AcademicSupervisionState) -> dict:
    """For 'general' intent messages, run request_analysis first to detect"""
    req_result = request_analysis_node(state)
    req_out = (req_result.get("module_outputs") or {}).get("request_analysis") or {}

    # If a request WAS detected, update next_module so response_node
    # generates an appropriate request-style response
    if req_out.get("request_detected"):
        req_result["next_module"] = "request"
    # Otherwise keep next_module as "general" for conversational response

    return req_result


def roadmap_node(state: AcademicSupervisionState) -> dict:
    roadmap_output = run_roadmap_workflow(state=state)
    existing_mo = dict(state.get("module_outputs") or {})
    existing_mo["roadmap"] = roadmap_output
    result = {
        "module_outputs": existing_mo,
        "audit_trace": append_audit(state, "roadmap_complete", {
            "roadmap_version": roadmap_output.get("roadmap_version"),
            "judge_score":     roadmap_output.get("judge_score"),
            "human_approved":  roadmap_output.get("human_approved"),
        }),
    }
    if roadmap_output.get("human_approved"):
        result["supervision_status"] = "active"
    return result


# ===========================================================================
# Graph factory
# ===========================================================================

def build_main_graph(professors_csv: str = "professors.csv") -> tuple:
    """Build and compile the role-aware main orchestration LangGraph."""
    graph = StateGraph(AcademicSupervisionState)

    risk_subgraph  = build_risk_assessment_graph()
    matching_node, matching_resources = _build_matching_adapter(csv_path=professors_csv)
    report_node    = _build_report_adapter()
    dashboard_node = _build_professor_dashboard(risk_subgraph=risk_subgraph)

    graph.add_node("session_gate",            session_gate_node)
    graph.add_node("professor_dashboard",     dashboard_node)
    graph.add_node("prompt_topic",            prompt_topic_node)
    graph.add_node("pending_approval",        pending_approval_node)
    graph.add_node("matching_node",           matching_node)
    graph.add_node("roadmap_node",            roadmap_node)
    graph.add_node("student_intent_router",   student_intent_router_node)
    graph.add_node("report_node",             report_node)
    graph.add_node("request_node",            request_node)
    graph.add_node("general_request_detect",  general_with_request_detection_node)
    graph.add_node("response_node",           response_node)

    graph.set_entry_point("session_gate")

    graph.add_conditional_edges(
        "session_gate",
        lambda s: s.get("next_module", "response"),
        {
            "professor_dashboard":   "professor_dashboard",
            "prompt_topic":          "prompt_topic",
            "pending_approval":      "pending_approval",
            "roadmap":               "roadmap_node",
            "student_intent_router": "student_intent_router",
            "response":              "response_node",
        },
    )
    graph.add_conditional_edges(
        "prompt_topic",
        lambda s: s.get("next_module", "response"),
        {"matching": "matching_node", "prompt_topic": "response_node", "response": "response_node"},
    )
    graph.add_edge("matching_node", "response_node")
    graph.add_conditional_edges(
        "pending_approval",
        lambda s: s.get("next_module", "response"),
        {"roadmap": "roadmap_node", "response": "response_node"},
    )
    graph.add_edge("roadmap_node", "response_node")
    graph.add_conditional_edges(
        "student_intent_router",
        lambda s: s.get("next_module", "general"),
        {"report": "report_node", "request": "request_node", "general": "general_request_detect"},
    )
    graph.add_edge("report_node",              "response_node")
    graph.add_edge("request_node",             "response_node")
    graph.add_edge("general_request_detect",   "response_node")
    graph.add_edge("professor_dashboard",      "response_node")
    graph.add_edge("response_node",       END)

    return graph.compile(checkpointer=get_checkpointer()), matching_resources


# ===========================================================================
# Public runner — with optional SQLite integration
# ===========================================================================

def run_supervision_system(
    graph,
    *,
    db:                  "Optional[AcademicDB]" = None,
    role:                Optional[str]  = None,
    query:               Optional[str]  = None,
    message_text:        Optional[str]  = None,
    student_id:          Optional[int]  = None,
    professor_id:        Optional[int]  = None,
    pdf_path:            Optional[str]  = None,
    student_profile:     Optional[dict] = None,
    supervision_status:  Optional[str]  = None,
    matching_approved:   Optional[bool] = None,
    preferred_departments: Optional[list] = None,
    preferred_research_areas: Optional[list] = None,
    excluded_professor_ids: Optional[list] = None,
    chat_history:        Optional[list] = None,
    existing_state:      Optional[AcademicSupervisionState] = None,
    thread_id:           Optional[str]  = None,
    attendance_rate:         Optional[float] = None,
    days_until_deadline:     Optional[int]   = None,
    days_delayed:            Optional[int]   = None,
    pending_count:           Optional[int]   = None,
    interactions_per_week:   Optional[float] = None,
) -> AcademicSupervisionState:
    """Run the orchestration graph with optional SQLite persistence."""
    input_text = query or message_text or ""
    tid = thread_id or (existing_state or {}).get("thread_id") or str(uuid.uuid4())[:8]

    # ── 1. Build base state ──────────────────────────────────────────────────
    if existing_state is not None:
        state = dict(existing_state)
        if input_text:
            state["query"]        = input_text
            state["message_text"] = input_text
    else:
        state = create_initial_state(
            role               = role,
            student_id         = student_id,
            professor_id       = professor_id,
            query              = input_text,
            message_text       = input_text,
            pdf_path           = pdf_path,
            supervision_status = supervision_status,
            matching_approved  = matching_approved,
            preferred_departments  = preferred_departments,
            preferred_research_areas = preferred_research_areas,
            excluded_professor_ids = excluded_professor_ids,
        )

    # ── 2. Load from DB (before invoke) ──────────────────────────────────────
    pre_chat_count = 0

    if db is not None and student_id is not None:
        if (role or state.get("role")) == "professor":
            db_data = db.load_state_for_professor(
                professor_id = professor_id or state.get("professor_id", 0),
                student_id   = student_id,
                thread_id    = tid,
            )
        else:
            db_data = db.load_state_for_student(student_id, tid)

        pre_chat_count = len(db_data.get("chat_history") or [])

        # DB fills gaps — treat empty defaults ([], {}, False) the same as None
        # so that create_initial_state's placeholders don't block real DB values.
        _EMPTY_DEFAULTS = (None, [], {}, False, 0)
        for key, db_val in db_data.items():
            if db_val is not None and state.get(key) in _EMPTY_DEFAULTS:
                state[key] = db_val

        # ── 2a. Load approved roadmap so response_node has full context ──────
        #    Active students chatting via "general" intent need the roadmap
        #    context for personalised responses.
        if (role or state.get("role")) == "student" and hasattr(db, "get_latest_roadmap"):
            try:
                existing_roadmap = db.get_latest_roadmap(student_id)
                if existing_roadmap:
                    mo = dict(state.get("module_outputs") or {})
                    if "roadmap" not in mo:
                        mo["roadmap"] = existing_roadmap
                        state["module_outputs"] = mo
            except Exception:
                pass  # non-critical — response_node will still work without it

    # ── 2b. Load rejected professor IDs for unmatched students ───────────────
    if (db is not None and student_id is not None
            and (role or state.get("role")) == "student"
            and (supervision_status or state.get("supervision_status")) == "unmatched"
            and hasattr(db, "get_rejected_professor_ids")):
        rejected_ids = db.get_rejected_professor_ids(student_id)
        if rejected_ids:
            # Merge with any IDs already in state (e.g. from caller)
            existing = set(state.get("excluded_professor_ids") or [])
            existing.update(int(x) for x in rejected_ids)
            state["excluded_professor_ids"] = list(existing)

    # ── 3. Apply explicit caller overrides ───────────────────────────────────
    if role               is not None: state["role"]                = role
    if supervision_status is not None: state["supervision_status"] = supervision_status
    if matching_approved  is not None: state["matching_approved"]  = matching_approved
    if pdf_path           is not None: state["pdf_path"]           = pdf_path
    if student_profile    is not None: state["student_profile"]    = student_profile
    if preferred_departments is not None: state["preferred_departments"] = preferred_departments
    if preferred_research_areas is not None: state["preferred_research_areas"] = preferred_research_areas
    if excluded_professor_ids is not None:
        # Merge — never lose IDs already loaded from DB in step 2b
        existing = set(state.get("excluded_professor_ids") or [])
        existing.update(int(x) for x in excluded_professor_ids)
        state["excluded_professor_ids"] = list(existing)
    if chat_history       is not None:
        state["chat_history"] = chat_history
        pre_chat_count = 0

    for field, value in {
        "attendance_rate":       attendance_rate,
        "days_until_deadline":   days_until_deadline,
        "days_delayed":          days_delayed,
        "pending_count":         pending_count,
        "interactions_per_week": interactions_per_week,
    }.items():
        if value is not None:
            state[field] = value

    state["thread_id"] = tid
    config = {"configurable": {"thread_id": tid}}

    # Snapshot the status BEFORE the graph runs so we can detect real changes
    pre_run_status   = state.get("supervision_status")
    pre_run_approved = state.get("matching_approved")

    logger.info(
        "run | thread=%s role=%s status=%s query='%s'",
        tid, state.get("role"), pre_run_status, input_text[:80],
    )

    # ── 4. Invoke the graph ───────────────────────────────────────────────────
    result = graph.invoke(state, config=config)

    # ── 4a. Check for HITL interrupt ─────────────────────────────────────────
    # When the graph hits an interrupt(), invoke() returns the partial state.
    # We check graph.get_state() for pending interrupts and attach them.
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
                    "run | graph interrupted with %d interrupt(s) — skipping DB save",
                    len(pending_interrupts),
                )
    except Exception as exc:
        logger.warning("run | interrupt detection failed: %s", exc)

    # ── 5. Save to DB (after invoke) ──────────────────────────────────────────
    # Skip full save when interrupted — the graph hasn't completed yet.
    # Only save the student message so the chat shows it, but don't save
    # final_answer (which doesn't exist yet) to avoid phantom responses.
    is_interrupted = bool(result.get("__interrupt__"))

    if db is not None and student_id is not None:
        if is_interrupted:
            # Only save the student's message, not a final_answer
            query = result.get("query") or result.get("message_text") or ""
            if query and (role or state.get("role")) == "student":
                db.append_message(
                    student_id=student_id,
                    thread_id=tid,
                    role="student",
                    content=query,
                )
            # Save partial audit trace
            db.save_audit_trace(
                thread_id=tid,
                audit_trace=result.get("audit_trace") or [],
                student_id=student_id,
            )
        else:
            db.save_state_after_run(
                result           = result,
                student_id       = student_id,
                thread_id        = tid,
                role             = role or state.get("role", "student"),
                pre_chat_count   = pre_chat_count,
                pre_run_status   = pre_run_status,
                pre_run_approved = pre_run_approved,
            )

    return result


# ===========================================================================
# CLI demo
# ===========================================================================

if __name__ == "__main__":
    from database import AcademicDB

    db = AcademicDB("./academic_supervision.db")
    db.upsert_student(
        student_id=1, name="Alice Johnson", degree="PhD", year=1,
        supervision_status="unmatched", matching_approved=False,
        attendance_rate=0.72, days_until_deadline=10, days_delayed=2, pending_count=1,
    )
    db.upsert_professor(
        professor_id=7, name="Dr. Smith",
        department="Computer Science", research_areas="NLP, machine learning",
    )

    graph, matching_resources = build_main_graph(professors_csv="professors.csv")
    print(f"Available departments: {matching_resources.unique_departments}")
    print(f"Available research areas: {matching_resources.unique_research_areas}")

    DEMOS = [
        dict(label="Student — first login (unmatched, no topic)",
             role="student", student_id=1),
        dict(label="Student — provides topic → matching",
             role="student", student_id=1,
             query="I want to work on NLP for clinical text"),
        dict(label="Student — active, general chat",
             role="student", student_id=1,
             supervision_status="active",
             query="Can you explain transformer attention?"),
        dict(label="Professor — dashboard",
             role="professor", professor_id=7, student_id=1),
    ]

    for demo in DEMOS:
        label = demo.pop("label")
        print(f"\n{'─'*65}\nDemo : {label}\n{'─'*65}")
        try:
            result = run_supervision_system(graph, db=db, **demo)
            print(f"  Routed to    : {result.get('next_module')}")
            print(f"  Status after : {result.get('supervision_status')}")
            print(f"  Answer       : {(result.get('final_answer') or '')[:200]}")
        except Exception as exc:
            print(f"  [ERROR] {exc}")

    print(f"\n{'='*65}\nDemo complete. DB: ./academic_supervision.db")
