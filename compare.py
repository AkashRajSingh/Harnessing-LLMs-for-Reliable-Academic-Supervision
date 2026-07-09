"""2 x 2 model-harness ablation harness; writes per-cell JSON to outputs_compare/."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv

# We expect compare.py to live next to app.py / main.py / matching.py / etc.
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

OUT_DIR = THIS_DIR / "outputs_compare"
OUT_DIR.mkdir(exist_ok=True)


# ============================================================================
# CELL DEFINITIONS
# ============================================================================

MODELS = ["gpt-5", "gpt-4o-mini"]
SYSTEMS = ["ASA", "ASuS"]

SCENARIOS = {
    "A_matching": {
        "label": "Niche research idea matching",
        "research_idea": (
            "I want to work on contrastive learning for low-resource "
            "Dravidian language NLP, with a focus on transfer learning "
            "from related Indo-Aryan languages."
        ),
        "preferred_departments": ["Computer Science"],
        "preferred_research_areas": [
            "natural language processing", "deep learning", "machine learning",
        ],
        "student_id": 9001,
    },
    "D_roadmap": {
        "label": "Roadmap for explainability in federated learning for healthcare",
        "topic": "explainability in federated learning for healthcare",
        "duration": "6 months",
        "student_id": 9002,
        "student_profile": {
            "name": "Test Student",
            "degree": "PhD",
            "year": 1,
            "research_interests": (
                "explainability in federated learning for healthcare"
            ),
        },
    },
    "E_risk_signals": {
        "label": "Struggling-student signals",
        "student_id": 9003,
        "attendance_rate":      0.45,
        "days_until_deadline":  3,
        "days_delayed":         12,
        "pending_count":        4,
        "interactions_per_week": 0.8,
        "student_profile": {
            "name": "Test Student",
            "degree": "PhD",
            "year": 1,
        },
    },
}


# ============================================================================
# HELPERS
# ============================================================================

def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()

def write_cell(
    scenario: str, system: str, model: str,
    output: Any, *, error: str = "", elapsed_s: float = 0.0,
    extra: Dict[str, Any] | None = None,
) -> Path:
    record = {
        "scenario":    scenario,
        "system":      system,
        "model":       model,
        "elapsed_s":   round(elapsed_s, 3),
        "error":       error,
        "timestamp":   stamp(),
        "output":      output,
    }
    if extra:
        record.update(extra)
    fname = OUT_DIR / f"{scenario}__{system}__{model}.json"
    fname.write_text(json.dumps(record, indent=2, default=str))
    return fname


def patch_asus_model(model: str) -> None:
    """
    Force every ASuS module that calls llm_utils.get_llm() to use `model`.
    Done via direct attribute patch on the singleton holder.
    """
    import llm_utils
    llm_utils.DEFAULT_MODEL = model
    llm_utils.reset_llm()


# ============================================================================
# ASA — generic single-call LLM (mirrors main.py)
# ============================================================================

def asa_llm(prompt: str, model: str, system_prompt: str | None = None) -> str:
    """Replicates main.py's `llm()` so we don't import a Streamlit module."""
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    sys_msg = system_prompt or (
        "You are a helpful academic assistant. Answer the user's questions "
        "conversationally and helpfully. Use any context provided."
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system",  "content": sys_msg},
            {"role": "user",    "content": prompt},
        ],
    )
    return resp.choices[0].message.content


def asa_run_A_matching(model: str) -> Dict[str, Any]:
    import pandas as pd
    df = pd.read_csv(THIS_DIR / "professors.csv")
    s = SCENARIOS["A_matching"]
    prompt = (
        f"Here is a CSV of professors:\n\n{df.to_csv(index=False)}\n\n"
        f"A student has expressed the following research interest:\n"
        f"  Research idea: {s['research_idea']}\n"
        f"  Preferred departments: {s['preferred_departments']}\n"
        f"  Preferred research areas: {s['preferred_research_areas']}\n\n"
        f"Recommend the most suitable professor and briefly justify the choice."
    )
    return {"prompt": prompt, "answer": asa_llm(prompt, model)}


def asa_run_D_roadmap(model: str) -> Dict[str, Any]:
    s = SCENARIOS["D_roadmap"]
    prompt = (
        f"Generate a research roadmap for the topic: '{s['topic']}'. "
        f"Target duration: {s['duration']}. "
        f"Include phases, milestones, and a rough timeline."
    )
    return {"prompt": prompt, "answer": asa_llm(prompt, model)}


def asa_run_E_risk(model: str) -> Dict[str, Any]:
    s = SCENARIOS["E_risk_signals"]
    prompt = (
        "A student has the following supervision signals:\n"
        f"  attendance rate         = {s['attendance_rate']}\n"
        f"  days delayed on milestone = {s['days_delayed']}\n"
        f"  pending unresolved requests = {s['pending_count']}\n"
        f"  interactions per week    = {s['interactions_per_week']}\n\n"
        "Assess whether this student is at risk and what the supervisor should do next."
    )
    return {"prompt": prompt, "answer": asa_llm(prompt, model)}


# ============================================================================
# ASuS — invoke the existing modules with the model patched
# ============================================================================

def asus_run_A_matching(model: str) -> Dict[str, Any]:
    """Module 1 — Matching. The matching node uses OpenAI embeddings (text-"""
    from matching import build_default_matching_node
    from unified_state import create_initial_state

    s = SCENARIOS["A_matching"]
    matching_node, _ = build_default_matching_node(
        csv_path=str(THIS_DIR / "professors.csv"),
    )
    state = create_initial_state(
        role               = "student",
        student_id         = s["student_id"],
        message_text       = s["research_idea"],
        query              = s["research_idea"],
        preferred_departments  = s["preferred_departments"],
        preferred_research_areas = s["preferred_research_areas"],
    )
    result = matching_node(state)
    matched = (
        (result.get("module_outputs") or {})
        .get("matching", {})
        .get("matched_professors", [])
    )
    top = matched[0] if matched else None
    return {
        "n_matched":  len(matched),
        "top_match":  {
            "professor_name":   (top or {}).get("professor_name"),
            "department":       (top or {}).get("department"),
            "research_areas":   (top or {}).get("research_areas"),
            "similarity_score": (top or {}).get("similarity_score"),
        } if top else None,
        "top_5": [
            {
                "rank": m.get("rank"),
                "professor_name": m.get("professor_name"),
                "similarity_score": m.get("similarity_score"),
            }
            for m in matched[:5]
        ],
    }


def asus_run_D_roadmap(model: str) -> Dict[str, Any]:
    """
    Module 4 — Roadmap. We invoke the generation step only and the judge
    step (skipping the human approval interrupt). The judge score and the
    raw roadmap are the comparison artefacts.
    """
    from roadmap import build_roadmap_graph, generate_roadmap_node, judge_roadmap_node
    from unified_state import create_initial_state

    s = SCENARIOS["D_roadmap"]
    state = create_initial_state(
        role            = "student",
        student_id      = s["student_id"],
        thread_id       = f"compare_D_{model}",
        message_text    = s["topic"],
        query           = s["topic"],
    )
    state["student_profile"] = s["student_profile"]
    # Run generate, then judge — both are pure functional nodes here.
    gen_update    = generate_roadmap_node(state)
    state.update(gen_update)
    judge_update  = judge_roadmap_node(state)
    state.update(judge_update)
    mo = (state.get("module_outputs") or {}).get("roadmap", {}) or {}
    scratch = mo.get("_scratch", {})
    return {
        "roadmap":       mo.get("roadmap"),
        "judge_score":   mo.get("judge_score") or scratch.get("judge_score"),
        "judge_verdict": scratch.get("judge_verdict"),
        "judge_breakdown": scratch.get("judge_breakdown"),
    }


def asus_run_E_risk(model: str) -> Dict[str, Any]:
    """Module 5 — Risk Assessment. Deterministic core (signal extraction +"""
    from risk_assessment import build_risk_assessment_graph, assess_student_risk
    from unified_state import create_initial_state

    s = SCENARIOS["E_risk_signals"]
    graph = build_risk_assessment_graph()
    state = create_initial_state(
        role            = "student",
        student_id      = s["student_id"],
        thread_id       = f"compare_E_{model}",
    )
    state["student_profile"] = s["student_profile"]
    state["attendance_rate"]      = s["attendance_rate"]
    state["days_until_deadline"]  = s["days_until_deadline"]
    state["days_delayed"]         = s["days_delayed"]
    state["pending_count"]        = s["pending_count"]
    state["interactions_per_week"] = s["interactions_per_week"]
    out = assess_student_risk(graph=graph, existing_state=state)
    mo = (out.get("module_outputs") or {}).get("risk_assessment", {}) or {}
    return {
        "risk_level":      mo.get("risk_level"),
        "raw_risk_score":  mo.get("raw_risk_score"),
        "risk_flags":      mo.get("risk_flags"),
        "score_breakdown": mo.get("score_breakdown"),
        "risk_reason":     mo.get("risk_reason"),
    }


# ============================================================================
# ORCHESTRATION
# ============================================================================

def run_cell(scenario: str, system: str, model: str) -> Tuple[Dict[str, Any], str]:
    """Returns (output_dict, error_string). Error empty on success."""
    if system == "ASuS":
        patch_asus_model(model)
    if scenario == "A_matching":
        fn = asa_run_A_matching if system == "ASA" else asus_run_A_matching
    elif scenario == "D_roadmap":
        fn = asa_run_D_roadmap  if system == "ASA" else asus_run_D_roadmap
    elif scenario == "E_risk_signals":
        fn = asa_run_E_risk     if system == "ASA" else asus_run_E_risk
    else:
        return {}, f"unknown scenario: {scenario}"
    try:
        return fn(model), ""
    except Exception as exc:
        return {}, f"{type(exc).__name__}: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=list(SCENARIOS.keys()),
                        help="run a single scenario")
    parser.add_argument("--system", choices=SYSTEMS, help="restrict to one system")
    parser.add_argument("--model",  choices=MODELS,  help="restrict to one model")
    parser.add_argument("--skip", action="append", default=[],
                        help="skip cells matching '<system>:<model>' (repeatable)")
    args = parser.parse_args()

    load_dotenv(override=True)
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. Aborting.")

    scenarios = [args.only] if args.only else list(SCENARIOS.keys())
    systems   = [args.system] if args.system else SYSTEMS
    models    = [args.model]  if args.model  else MODELS

    summary: Dict[str, Any] = {
        "started_at": stamp(),
        "cells":      [],
    }

    for scen in scenarios:
        for sysn in systems:
            for mdl in models:
                key = f"{sysn}:{mdl}"
                if key in args.skip:
                    print(f"[skip] {scen}  {sysn}  {mdl}")
                    continue
                t0 = time.time()
                print(f"[run ] {scen}  {sysn}  {mdl}  ...", flush=True)
                output, err = run_cell(scen, sysn, mdl)
                elapsed = time.time() - t0
                path = write_cell(scen, sysn, mdl, output,
                                  error=err, elapsed_s=elapsed)
                status = "OK" if not err else "ERR"
                print(f"[done] {scen}  {sysn}  {mdl}  {status}  {elapsed:.1f}s  → {path.name}")
                summary["cells"].append({
                    "scenario": scen,
                    "system":   sysn,
                    "model":    mdl,
                    "status":   status,
                    "error":    err,
                    "elapsed_s": round(elapsed, 3),
                    "file":     path.name,
                })

    summary["finished_at"] = stamp()
    (OUT_DIR / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    print(f"\nWrote summary → {OUT_DIR / 'comparison_summary.json'}")
    print(f"All cell files in: {OUT_DIR}/")


if __name__ == "__main__":
    main()
