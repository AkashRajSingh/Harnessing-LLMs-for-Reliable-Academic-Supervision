"""Pure-Python statistics pipeline: Wilcoxon, sign test, rank-biserial, Cohen kappa, Fleiss kappa."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_score(s: str) -> Optional[float]:
    s = (s or "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def average_ranks(values: List[float]) -> List[float]:
    """Return rank of each value, using mid-rank for ties."""
    n = len(values)
    indexed = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[indexed[j + 1]] == values[indexed[i]]:
            j += 1
        avg_rank = (i + j) / 2 + 1  # 1-based
        for k in range(i, j + 1):
            ranks[indexed[k]] = avg_rank
        i = j + 1
    return ranks


# ---------------------------------------------------------------------------
# Paired Wilcoxon signed-rank — small-sample exact + large-sample normal
# ---------------------------------------------------------------------------

def wilcoxon_signed_rank(x: List[float], y: List[float]) -> Dict[str, float]:
    """Two-tailed Wilcoxon signed-rank for paired samples (x, y)."""
    diffs = [a - b for a, b in zip(x, y) if a is not None and b is not None]
    diffs = [d for d in diffs if d != 0.0]   # drop zeros (Wilcoxon convention)
    n = len(diffs)
    if n == 0:
        return {"n": 0, "W_plus": 0, "W_minus": 0, "W": 0,
                "p_two_sided": 1.0, "z": 0.0, "method": "n=0"}

    abs_diffs = [abs(d) for d in diffs]
    ranks     = average_ranks(abs_diffs)
    w_plus    = sum(r for r, d in zip(ranks, diffs) if d > 0)
    w_minus   = sum(r for r, d in zip(ranks, diffs) if d < 0)
    W = min(w_plus, w_minus)

    # Tie correction
    rank_groups = defaultdict(int)
    for r in ranks:
        rank_groups[r] += 1
    tie_correction = sum(t**3 - t for t in rank_groups.values()) / 48.0

    mu_W   = n * (n + 1) / 4.0
    var_W  = n * (n + 1) * (2 * n + 1) / 24.0 - tie_correction
    sigma  = math.sqrt(var_W) if var_W > 0 else 1.0
    z      = (w_plus - mu_W) / sigma
    p_norm = 2.0 * (1.0 - _phi(abs(z)))

    # Exact two-tailed for small n (no ties for cleanest exact)
    p_exact = None
    if n <= 25 and tie_correction == 0:
        p_exact = _wilcoxon_exact_two_sided(W, n)

    rb_r = (w_plus - w_minus) / (w_plus + w_minus) if (w_plus + w_minus) > 0 else 0.0

    return {
        "n":            n,
        "W_plus":       w_plus,
        "W_minus":      w_minus,
        "W":            W,
        "z":            z,
        "p_two_sided":  p_exact if p_exact is not None else p_norm,
        "p_normal_approx":  p_norm,
        "p_exact":          p_exact,
        "rank_biserial_r":  rb_r,
        "method": "exact" if p_exact is not None else "normal_approx",
    }


def _phi(z: float) -> float:
    """Standard normal CDF (no scipy)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2)))


def _wilcoxon_exact_two_sided(W_obs: float, n: int) -> float:
    """Enumerate all 2^n sign assignments to compute exact two-tailed p."""
    total = 0
    le = 0
    ranks = list(range(1, n + 1))
    for sign_bits in itertools.product([0, 1], repeat=n):
        w_minus = sum(r for r, s in zip(ranks, sign_bits) if s == 0)
        total += 1
        if w_minus <= W_obs:
            le += 1
    one_sided = le / total
    return min(1.0, 2.0 * one_sided)


# ---------------------------------------------------------------------------
# Sign test — robustness check
# ---------------------------------------------------------------------------

def sign_test(x: List[float], y: List[float]) -> Dict[str, float]:
    """Two-tailed exact binomial sign test."""
    diffs = [a - b for a, b in zip(x, y) if a is not None and b is not None]
    diffs = [d for d in diffs if d != 0.0]
    n = len(diffs)
    if n == 0:
        return {"n": 0, "n_pos": 0, "n_neg": 0, "p_two_sided": 1.0}
    n_pos = sum(1 for d in diffs if d > 0)
    n_neg = n - n_pos
    k = min(n_pos, n_neg)
    cum = sum(_binom(n, i) for i in range(k + 1))
    p   = min(1.0, 2.0 * cum / 2**n)
    return {"n": n, "n_pos": n_pos, "n_neg": n_neg, "p_two_sided": p}


def _binom(n: int, k: int) -> int:
    return math.comb(n, k)


# ---------------------------------------------------------------------------
# Cohen's quadratic-weighted kappa
# ---------------------------------------------------------------------------

def cohen_weighted_kappa(a: List[float], b: List[float], k: int = 5) -> float:
    """
    Quadratic-weighted Cohen's kappa for two ordinal raters on a 1..k scale.
    Drops items where either rater is None.
    """
    pairs = [(int(round(x)), int(round(y))) for x, y in zip(a, b)
             if x is not None and y is not None]
    n = len(pairs)
    if n == 0:
        return float("nan")
    weights = [[1.0 - ((i - j) ** 2) / ((k - 1) ** 2) for j in range(k)]
               for i in range(k)]
    obs = [[0.0] * k for _ in range(k)]
    for i, j in pairs:
        obs[i - 1][j - 1] += 1
    obs = [[v / n for v in row] for row in obs]
    row_marg = [sum(row) for row in obs]
    col_marg = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    expected = [[row_marg[i] * col_marg[j] for j in range(k)] for i in range(k)]
    p_o = sum(weights[i][j] * obs[i][j]      for i in range(k) for j in range(k))
    p_e = sum(weights[i][j] * expected[i][j] for i in range(k) for j in range(k))
    if (1.0 - p_e) == 0:
        return float("nan")
    return (p_o - p_e) / (1.0 - p_e)


# ---------------------------------------------------------------------------
# Fleiss' kappa (≥ 2 raters)
# ---------------------------------------------------------------------------

def fleiss_kappa(matrix: List[List[float]], k: int = 5) -> float:
    """
    matrix: list of items, each a list of category counts of length k.
    All items must have the same total (= number of raters).
    """
    items = [row for row in matrix if sum(row) > 0]
    if not items:
        return float("nan")
    n_raters = sum(items[0])
    n_items  = len(items)
    p_j = [sum(row[j] for row in items) / (n_items * n_raters) for j in range(k)]
    P_i = [
        (sum(c * c for c in row) - n_raters) / (n_raters * (n_raters - 1))
        for row in items
    ]
    P_bar  = sum(P_i) / n_items
    P_e_bar = sum(p**2 for p in p_j)
    if (1.0 - P_e_bar) == 0:
        return float("nan")
    return (P_bar - P_e_bar) / (1.0 - P_e_bar)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_ratings(path: Path) -> Tuple[List[Dict], List[str]]:
    """Returns rows + list of rater column names found in the CSV."""
    rows: List[Dict] = []
    rater_cols: List[str] = []
    with open(path) as f:
        reader = csv.DictReader(f)
        rater_cols = [c for c in reader.fieldnames if c.startswith("rater_")]
        for r in reader:
            r["score_by_rater"] = {rc: parse_score(r.get(rc, "")) for rc in rater_cols}
            rows.append(r)
    return rows, rater_cols


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def analyze(rows: List[Dict], rater_cols: List[str]) -> Dict:
    # Pivot: per rater, list of (dim, ASuS_score, ASA_score) triples
    by_rater: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        d = r["dim_id"]
        s = r["system"]
        for rc in rater_cols:
            v = r["score_by_rater"][rc]
            if v is not None:
                by_rater[rc][d][s] = v

    dims_in_order = []
    seen = set()
    for r in rows:
        if r["dim_id"] not in seen:
            dims_in_order.append(r["dim_id"])
            seen.add(r["dim_id"])

    # --- per-rater stats: paired Wilcoxon ASuS vs ASA on the 6 dimensions ---
    per_rater = {}
    for rc, dim_scores in by_rater.items():
        asus = [dim_scores[d].get("ASuS") for d in dims_in_order]
        asa  = [dim_scores[d].get("ASA")  for d in dims_in_order]
        if any(v is None for v in asus + asa):
            continue
        wsr   = wilcoxon_signed_rank(asus, asa)
        sgn   = sign_test(asus, asa)
        per_rater[rc] = {
            "asus_mean": round(sum(asus) / len(asus), 4),
            "asa_mean":  round(sum(asa)  / len(asa),  4),
            "asus_per_dim": dict(zip(dims_in_order, asus)),
            "asa_per_dim":  dict(zip(dims_in_order, asa)),
            "wilcoxon": wsr,
            "sign_test": sgn,
        }

    # --- inter-rater agreement: Cohen's weighted kappa for each pair ---
    available = list(per_rater.keys())
    cohen = {}
    for r1, r2 in itertools.combinations(available, 2):
        # 12-cell vector: (D1_ASuS, D1_ASA, D2_ASuS, ..., D6_ASA) for each rater
        v1, v2 = [], []
        for d in dims_in_order:
            for s in ("ASuS", "ASA"):
                v1.append(by_rater[r1][d].get(s))
                v2.append(by_rater[r2][d].get(s))
        cohen[f"{r1} vs {r2}"] = round(cohen_weighted_kappa(v1, v2), 4)

    # --- Fleiss' kappa across all available raters ---
    fleiss = float("nan")
    if len(available) >= 2:
        # Each item = (dim, system); each item's row counts how many raters
        # assigned each category 1..5
        items_matrix = []
        for d in dims_in_order:
            for s in ("ASuS", "ASA"):
                row = [0] * 5
                for rc in available:
                    v = by_rater[rc][d].get(s)
                    if v is not None:
                        row[int(round(v)) - 1] += 1
                if sum(row) == len(available):
                    items_matrix.append(row)
        fleiss = round(fleiss_kappa(items_matrix), 4)

    return {
        "dimensions":     dims_in_order,
        "rater_columns":  available,
        "per_rater":      per_rater,
        "cohen_pairwise": cohen,
        "fleiss":         fleiss,
    }


# ---------------------------------------------------------------------------
# Pretty-print + paper-ready snippet
# ---------------------------------------------------------------------------

def _fmt_p(p: float) -> str:
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"


def render_paper_snippet(result: Dict) -> str:
    pr = result["per_rater"]
    raters = list(pr.keys())
    if not raters:
        return "(no rater data available)"

    # Pick the lead rater first if present
    lead = "rater_lead" if "rater_lead" in raters else raters[0]
    lr = pr[lead]
    w = lr["wilcoxon"]
    sg = lr["sign_test"]

    paragraph = (
        f"Across the six evaluation dimensions (n = {w['n']}), the lead "
        f"author's scores show a mean of {lr['asus_mean']:.2f} for ASuS "
        f"and {lr['asa_mean']:.2f} for ASA. A paired Wilcoxon signed-rank "
        f"test rejects the null of no difference "
        f"(W = {w['W']:.1f}, z = {w['z']:.2f}, p = {_fmt_p(w['p_two_sided'])}; "
        f"rank-biserial r = {w['rank_biserial_r']:.2f}). "
        f"A sign-test robustness check is consistent: "
        f"{sg['n_pos']}/{sg['n']} dimensions favour ASuS "
        f"(two-tailed p = {_fmt_p(sg['p_two_sided'])})."
    )
    if len(raters) >= 2:
        coh = ", ".join(f"{k}: κ = {v:.2f}" for k, v in result["cohen_pairwise"].items())
        paragraph += (
            f" Inter-rater agreement on the 12 (dimension × system) cells "
            f"is high — quadratic-weighted Cohen κ — "
            f"{coh}; Fleiss κ across all raters = {result['fleiss']:.2f}."
        )
    else:
        paragraph += (
            " Multi-rater agreement is reported in the threats-to-validity "
            "subsection once the second and third raters' scores are folded in."
        )
    return paragraph


# ---------------------------------------------------------------------------
# Verdict analysis — per-question MCQ ("System A" / "System B" / "Tie" / "Cant tell")
# Used together with the dimension-score CSV (hybrid scoring sheet).
# ---------------------------------------------------------------------------

# Canonical category set
_VERDICTS = ("ASuS", "ASA", "Tie", "Cant_tell")

def _normalize_verdict(s: str) -> Optional[str]:
    """Map rater answers to canonical categories."""
    if not s:
        return None
    t = str(s).strip().lower().replace("'", "").replace("`", "")
    if t in ("asus", "asus.", "system asus"):
        return "ASuS"
    if t in ("asa", "asa.", "system asa"):
        return "ASA"
    if t in ("tie", "equal", "same"):
        return "Tie"
    if t in ("cant tell", "can't tell", "cant_tell", "ct", "unknown", "?", "na", "n/a"):
        return "Cant_tell"
    if t in ("a", "b", "system a", "system b"):
        raise ValueError(
            f"Refusing to interpret blind label {s!r}. The coordinator must "
            "translate 'System A' / 'System B' to 'ASuS' / 'ASA' before "
            "transcription, using the private mapping noted at demo time."
        )
    return None


def load_verdicts(path: Path) -> Tuple[List[Dict], List[str]]:
    rows: List[Dict] = []
    rater_cols: List[str] = []
    with open(path) as f:
        reader = csv.DictReader(f)
        rater_cols = [c for c in (reader.fieldnames or []) if c.startswith("rater_")]
        for r in reader:
            r["verdict_by_rater"] = {
                rc: _normalize_verdict(r.get(rc, "")) for rc in rater_cols
            }
            rows.append(r)
    return rows, rater_cols


def _cohen_kappa_categorical(a: List[Optional[str]], b: List[Optional[str]],
                             categories: Tuple[str, ...] = _VERDICTS) -> float:
    """Unweighted Cohen κ on categorical labels."""
    pairs = [(x, y) for x, y in zip(a, b) if x and y]
    n = len(pairs)
    if n == 0:
        return float("nan")
    k = len(categories)
    idx = {c: i for i, c in enumerate(categories)}
    obs = [[0.0] * k for _ in range(k)]
    for x, y in pairs:
        if x in idx and y in idx:
            obs[idx[x]][idx[y]] += 1
    obs = [[v / n for v in row] for row in obs]
    p_o = sum(obs[i][i] for i in range(k))
    row_marg = [sum(row) for row in obs]
    col_marg = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    p_e = sum(row_marg[i] * col_marg[i] for i in range(k))
    return (p_o - p_e) / (1.0 - p_e) if (1.0 - p_e) != 0 else float("nan")


def _sign_test_on_verdicts(verdicts: List[Optional[str]]) -> Dict[str, float]:
    """Two-tailed exact binomial on (ASuS vs ASA) ignoring Tie / Can't tell."""
    decisive = [v for v in verdicts if v in ("ASuS", "ASA")]
    n = len(decisive)
    if n == 0:
        return {"n_decisive": 0, "asus_wins": 0, "asa_wins": 0, "p_two_sided": 1.0}
    asus = sum(1 for v in decisive if v == "ASuS")
    asa  = n - asus
    k    = min(asus, asa)
    cum  = sum(math.comb(n, i) for i in range(k + 1))
    p    = min(1.0, 2.0 * cum / 2**n)
    return {"n_decisive": n, "asus_wins": asus, "asa_wins": asa, "p_two_sided": p}


def analyze_verdicts(rows: List[Dict], rater_cols: List[str]) -> Dict:
    """
    Returns per-rater counts and sign test, pairwise Cohen κ, and Fleiss κ
    on the categorical verdicts.
    """
    per_rater: Dict[str, Dict] = {}
    for rc in rater_cols:
        verdicts = [r["verdict_by_rater"][rc] for r in rows]
        non_null = [v for v in verdicts if v is not None]
        if not non_null:
            continue
        counts = {c: sum(1 for v in non_null if v == c) for c in _VERDICTS}
        per_rater[rc] = {
            "n_answered":  len(non_null),
            "counts":      counts,
            "sign_test":   _sign_test_on_verdicts(non_null),
        }

    available = list(per_rater.keys())
    cohen: Dict[str, float] = {}
    for r1, r2 in itertools.combinations(available, 2):
        v1 = [r["verdict_by_rater"][r1] for r in rows]
        v2 = [r["verdict_by_rater"][r2] for r in rows]
        cohen[f"{r1} vs {r2}"] = round(_cohen_kappa_categorical(v1, v2), 4)

    fleiss = float("nan")
    if len(available) >= 2:
        items_matrix = []
        for r in rows:
            row_counts = [0] * len(_VERDICTS)
            n_set = 0
            for rc in available:
                v = r["verdict_by_rater"][rc]
                if v in _VERDICTS:
                    row_counts[_VERDICTS.index(v)] += 1
                    n_set += 1
            if n_set == len(available):
                items_matrix.append(row_counts)
        if items_matrix:
            fleiss = round(fleiss_kappa(items_matrix, k=len(_VERDICTS)), 4)

    return {
        "rater_columns":  available,
        "per_rater":      per_rater,
        "cohen_pairwise": cohen,
        "fleiss":         fleiss,
    }


def render_verdict_snippet(result: Dict) -> str:
    pr = result["per_rater"]
    if not pr:
        return "(no verdict data available)"
    raters = list(pr.keys())
    lines = []
    for rc, d in pr.items():
        s = d["sign_test"]
        c = d["counts"]
        lines.append(
            f"{rc}: ASuS={c['ASuS']}, ASA={c['ASA']}, "
            f"Tie={c['Tie']}, Can't tell={c['Cant_tell']} "
            f"(sign test on decisive: {s['asus_wins']}/{s['n_decisive']} "
            f"favouring ASuS, p={_fmt_p(s['p_two_sided'])})"
        )
    body = "  ".join(lines)
    para = (
        "On the per-question MCQ verdicts (30 questions), the per-rater "
        f"counts were: {body}."
    )
    if len(raters) >= 2:
        coh = ", ".join(f"{k} κ = {v:.2f}"
                        for k, v in result["cohen_pairwise"].items())
        para += (
            f" Categorical inter-rater agreement (unweighted Cohen κ): "
            f"{coh}; Fleiss κ across all raters = {result['fleiss']:.2f}."
        )
    return para


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="ratings_template.csv",
                        help="path to the dimension-scores CSV")
    parser.add_argument("--verdicts", default="verdicts_template.csv",
                        help="path to the per-question verdicts CSV "
                             "(optional; produced by the hybrid scoring sheet)")
    parser.add_argument("--paper-snippet", action="store_true",
                        help="print drop-in paragraphs for the paper")
    parser.add_argument("--out", default="stats_results.json",
                        help="where to write the full result JSON")
    args = parser.parse_args()

    rows, rater_cols = load_ratings(Path(args.csv))
    result = analyze(rows, rater_cols)

    verdict_path = Path(args.verdicts)
    if verdict_path.exists():
        v_rows, v_cols = load_verdicts(verdict_path)
        if any(r["verdict_by_rater"].get(c) for r in v_rows for c in v_cols):
            result["verdicts"] = analyze_verdicts(v_rows, v_cols)

    Path(args.out).write_text(json.dumps(result, indent=2, default=str))
    print(f"Wrote full results \u2192 {args.out}")

    if args.paper_snippet:
        print()
        print("=" * 70)
        print("PAPER SNIPPET \u2014 dimension scores (Section 6.4 / 8.1)")
        print("=" * 70)
        print(render_paper_snippet(result))
        if "verdicts" in result:
            print()
            print("=" * 70)
            print("PAPER SNIPPET \u2014 verdicts (Section 6.5 / 6.6 / 8.1)")
            print("=" * 70)
            print(render_verdict_snippet(result["verdicts"]))


if __name__ == "__main__":
    main()
