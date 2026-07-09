# Harnessing LLMs for Reliable Academic Supervision — Artefacts

This bundle contains the code and data referenced in the paper "Harnessing LLMs for Reliable Academic Supervision: A Case Study in Harness Engineering" and the accompanying M.Tech thesis (Akash Raj, IIT Jodhpur, SAIDE).

Two systems are included: ASuS (the harness-engineered multi-module system) and ASA (the single-LLM baseline). Both run against the same fifty-professor seed dataset.

## Folder layout

```
artefacts/
  asus/                 ASuS modules and orchestration
    matching.py         Module 1, symbolic-semantic professor matching
    report_evaluation.py Module 2, HITL-gated progress-report evaluation
    request_analysis.py Module 3, request detection and resolution
    roadmap.py          Module 4, LLM-as-judge roadmap generation
    risk_assessment.py  Module 5, deterministic weighted risk scoring
    chat_summary.py     Module 6, chat-history summarisation
    response_node.py    Final response composer
    main_graph.py       LangGraph orchestration entry point
    unified_state.py    AcademicSupervisionState TypedDict
    llm_utils.py        Shared ChatOpenAI singleton
    checkpointer.py     SQLite checkpointer for resume-after-interrupt
    database.py         SQLite application layer
  asa/
    main.py             ASA baseline (Streamlit single-LLM chat)
  data/
    professors.csv      Seed dataset, 50 professors x 14 departments
    ratings.csv         Ten-rater dimension scores
    verdicts.csv        Ten-rater per-question MCQ verdicts
    stats_results.json  Full statistical output (Wilcoxon, Cohen, Fleiss)
    ablation_mapping_coordinator.csv  Variant -> (system, model) mapping
    ASuS_vs_ASA_Scoring_Sheet.docx    Printable rater sheet
    Ablation_Scoring_Sheet.docx       Printable ablation rater sheet
  outputs_compare/      Twelve ablation cell outputs + summary
  compare.py            2 x 2 model-harness ablation harness
  compute_stats.py      Statistics pipeline (Wilcoxon, sign, rank-biserial, Cohen, Fleiss)
```

## Setup

Python 3.10 or later is required. Install dependencies:

```
pip install streamlit langchain langchain-openai langgraph chromadb pydantic openai python-dotenv pandas PyPDF2 PyMuPDF
```

Create a `.env` file in the project root (the same folder that contains `asus/` and `asa/`):

```
OPENAI_API_KEY=sk-your-real-key-goes-here
```

The shared LLM singleton (`asus/llm_utils.py`) loads this file lazily on the first `get_llm()` call. Without a valid key, the call raises `EnvironmentError` rather than silently failing.

## Running ASuS (the harness-engineered system)

ASuS is a LangGraph application driven from the orchestration entry point:

```
python -m asus.main_graph
```

The first run creates two SQLite files in the working directory:

- `academic_supervision.db` — application state (users, students, professors, supervisions, requests, roadmap versions, risks, audit log).
- `langgraph_checkpoints.db` — LangGraph checkpointer for resuming across HITL interrupts.

These can be wiped independently without losing the other.

## Running ASA (the single-LLM baseline)

ASA is a Streamlit application:

```
streamlit run asa/main.py
```

It logs in as a student or professor, dumps the faculty CSV plus the user profile into the system prompt, and makes one OpenAI chat-completion call per turn.

## Reproducing the §6.7 ablation

`compare.py` runs the 2 x 2 ablation (ASA, ASuS) x (GPT-5, GPT-4o-mini) on the three LLM-sensitive scenarios. It reuses the production ASuS modules unchanged and patches `llm_utils.DEFAULT_MODEL` between cells:

```
python compare.py
```

Each cell's prompt, raw output, per-criterion judge score where applicable, and elapsed time are written as JSON under `outputs_compare/`:

```
outputs_compare/
  A_matching__ASuS__gpt-4o-mini.json
  A_matching__ASuS__gpt-5.json
  D_roadmap__ASuS__gpt-4o-mini.json
  ...
  comparison_summary.json
```

All twelve cells complete in under six minutes against the OpenAI API.

## Reproducing the §6.4 statistical analysis

`compute_stats.py` is a pure-Python statistics pipeline. No SciPy or NumPy is required:

```
python compute_stats.py --csv data/ratings.csv --verdicts data/verdicts.csv \
                       --out stats_results.json --paper-snippet
```

It produces:

- Per-rater paired Wilcoxon signed-rank test (with mid-rank tie correction and exact small-sample fallback when no ties).
- Two-tailed exact binomial sign test (robustness check).
- Rank-biserial effect size.
- Quadratic-weighted Cohen's kappa for every rater pair.
- Fleiss' kappa across all raters.
- Per-rater verdict counts and the categorical sign test on decisive verdicts.

The `--paper-snippet` flag prints drop-in paragraphs for §6.4 of the thesis.

### Substituting your own statistical tests

The pipeline is intentionally pure Python and modular, so any of the test functions can be replaced with a SciPy or R-backed equivalent without changing the rest of the pipeline:

- Replace `wilcoxon_signed_rank()` with `scipy.stats.wilcoxon(x, y, alternative="two-sided", correction=False)` and the output keys can be plugged into the existing render path.
- Replace `cohen_weighted_kappa()` with `sklearn.metrics.cohen_kappa_score(a, b, weights="quadratic")`.
- Replace `fleiss_kappa()` with `statsmodels.stats.inter_rater.fleiss_kappa(table)` where `table` is the items x categories matrix.

The CSV input formats are stable, so a drop-in replacement is straightforward.

## Verifying the headline numbers

Every quantitative claim in the thesis has a canonical source in this bundle. The thesis contains a lookup table mapping each number to its source file and key. Specifically:

- Headline means, Wilcoxon p-values, Cohen kappa, Fleiss kappa, verdict counts: `data/stats_results.json`.
- Ablation cell-level observations (similarity 0.179, judge score 0.883, risk score 0.7775): `outputs_compare/*.json`.
- Harness configuration constants (judge pass score 0.75, signal thresholds 0.85 / 0.65, etc.): the corresponding ASuS module source.
- Architectural choices (top-10 matches, three report categories, six judge criteria, six risk signals): `asus/matching.py`, `asus/report_evaluation.py`, `asus/roadmap.py`, `asus/risk_assessment.py`.

To re-derive every statistical number from the raw rater data, run `compute_stats.py` against `data/ratings.csv` and `data/verdicts.csv` and compare the output to `data/stats_results.json`.

## Notes on reproducibility

- The chat models used in the thesis are OpenAI's `gpt-5` (for ASA) and `gpt-4o-mini` (for ASuS). The exact model snapshots may evolve at OpenAI's discretion; rerunning the ablation in the future may produce slightly different judge scores while the structural observations remain.
- The matching module uses OpenAI's `text-embedding-3-small`. The Chroma index is recreated from `professors.csv` on the first run.
- Temperature is set to 0 for all ASuS calls (`llm_utils.DEFAULT_TEMPERATURE`); ASA uses the default temperature.
- The deterministic risk core in `risk_assessment.py` is fully reproducible from the input signals and is independent of the chat model.

## Contact

Akash Raj — m25ai1116@iitj.ac.in
Supervisor: Dr. Pranjal Protim Borah, School of Design, IIT Jodhpur
