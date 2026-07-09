"""Build the BLIND multi-rater scoring sheet for ASuS vs ASA evaluation."""

import csv
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

WORKSPACE      = Path("/sessions/clever-cool-goodall/mnt/acad_new")
SHEET_DOCX     = WORKSPACE / "ASuS_vs_ASA_Scoring_Sheet.docx"
VERDICTS_CSV   = WORKSPACE / "verdicts_template.csv"
SCORES_CSV     = WORKSPACE / "ratings_template.csv"

# ---------------------------------------------------------------------------
# Question bank — 30 questions across 6 dimensions
# Order intentionally mixes "ASuS-favouring" and "ASA-favouring" framings
# wherever possible (live-demo neutrality).  No verdicts shown to raters.
# ---------------------------------------------------------------------------

DIMENSIONS = [
    {
        "id":   "D1",
        "name": "Grounding and hallucination resistance",
        "blurb": (
            "Are the system's claims tied to actual data in the dataset / "
            "inputs, or does it produce plausible-sounding content that "
            "isn't traceable to anything? Targets: symbolic filtering, "
            "semantic retrieval, and metadata-guarded outputs."
        ),
        "questions": [
            ("Q1", "When recommending a professor, does the system reference verifiable "
                   "details from the dataset (specific paper titles, ongoing projects, "
                   "department), or generic plausible-sounding claims?"),
            ("Q2", "For a research idea clearly outside the available faculty's expertise, "
                   "does the system signal a weak/no match, or confidently recommend a "
                   "professor anyway?"),
            ("Q3", "In a risk explanation, are the cited factors traceable to the input "
                   "signals (attendance, delay, etc.), or is it generic 'the student may "
                   "be struggling' prose?"),
            ("Q4", "If you ask the system about a professor not in the dataset, does it "
                   "refuse / say it doesn't know, or fabricate plausible details?"),
            ("Q5", "When two professors have similar profiles, is the differentiation "
                   "based on real content differences, or invented distinctions?"),
        ],
    },
    {
        "id":   "D2",
        "name": "Explainability and reasoning visibility",
        "blurb": (
            "Can you see WHY the system reached a decision in a form you "
            "can inspect, compare, or audit — or only as prose to be "
            "trusted? Targets: similarity scores, judge breakdowns, typed "
            "module outputs, request priority labels."
        ),
        "questions": [
            ("Q6", "For a professor recommendation, is the rationale expressed as a "
                   "comparable number or score, or only as a verbal justification?"),
            ("Q7", "For a risk assessment, are the individual contributing factors "
                   "(per-signal weights or contributions) visible, or only the final "
                   "verdict?"),
            ("Q8", "For a roadmap, is the basis for accepting the draft visible "
                   "(e.g., per-criterion judge scores), or only the final roadmap text?"),
            ("Q9", "For a classified request, are the type and priority surfaced as "
                   "explicit labels you can act on, or buried inside prose?"),
            ("Q10", "If you ask 'why' about any specific decision, can the system point "
                    "to a recorded input/score/rule, or only restate a justification?"),
        ],
    },
    {
        "id":   "D3",
        "name": "Consistency and reproducibility",
        "blurb": (
            "Does the same input produce the same structural decision "
            "every time, or does it drift with phrasing and re-runs? "
            "Targets: deterministic core (risk weights, thresholds), "
            "LangGraph state, symbolic filtering, stable enums."
        ),
        "questions": [
            ("Q11", "When the exact same student input is given twice, is the headline "
                    "decision (recommended professor, request type, risk level) the same, "
                    "or does it drift between runs?"),
            ("Q12", "When asked to explain the same earlier decision a second time, is "
                    "the explanation the same, or freshly regenerated and potentially "
                    "different?"),
            ("Q13", "If the same risk signals are presented in slightly different "
                    "conversational wordings, is the risk level identical?"),
            ("Q14", "Are categorical outputs (request type, report category, risk level) "
                    "drawn from a stable, named set, or do labels drift across runs?"),
            ("Q15", "For two students with near-identical signals, are the resulting "
                    "outputs (scores, labels, recommendations) consistent, or do they "
                    "vary by superficial phrasing differences?"),
        ],
    },
    {
        "id":   "D4",
        "name": "Process integrity and self-correction",
        "blurb": (
            "When the first output could be wrong, does the system have a "
            "structural mechanism to catch it before the user sees it? "
            "Targets: LLM-as-judge with retry, HITL confirmation gates, "
            "follow-up resolution check, schema validation."
        ),
        "questions": [
            ("Q16", "If the first draft of a roadmap is weak, is there visible evidence "
                    "of a review / retry step, or is the first draft simply delivered?"),
            ("Q17", "For high-stakes outputs (final report summary, approved roadmap), "
                    "is there a human confirmation step, or does the system commit "
                    "unilaterally?"),
            ("Q18", "For ambiguous classification (could be technical or operational), "
                    "does the system surface uncertainty or seek confirmation, rather "
                    "than silently committing?"),
            ("Q19", "After offering a fix for a technical issue, does the system check "
                    "whether the fix worked, or end the interaction assuming success?"),
            ("Q20", "When the system might be wrong (low confidence, weak match, missing "
                    "data), does it convey that uncertainty, or present everything with "
                    "the same confident tone?"),
        ],
    },
    {
        "id":   "D5",
        "name": "Cognitive load and actionability",
        "blurb": (
            "How much extra reading and re-interpretation does the "
            "recipient need before they can act on the output? Targets: "
            "typed structured outputs, named fields, priority labels, "
            "explicit next-step affordances."
        ),
        "questions": [
            ("Q21", "After receiving a recommendation, can a busy reader act on it in "
                    "under a minute, or do they need to re-read and infer the action?"),
            ("Q22", "For a risk narrative, is the recommended next step explicit, or do "
                    "you have to infer it from the prose?"),
            ("Q23", "For a roadmap, are phases, milestones, and deliverables "
                    "individually scannable, or fused into a paragraph?"),
            ("Q24", "For a classified request, are the type and priority immediately "
                    "legible (e.g., bold field, label, badge), or buried in narrative?"),
            ("Q25", "After reading any output, is it clear what the recipient should do "
                    "next, or do they need to ask a follow-up clarifying question?"),
        ],
    },
    {
        "id":   "D6",
        "name": "Constraint adherence and predictability",
        "blurb": (
            "Does the system stay within its stated bounds, respect "
            "user-specified constraints, and behave predictably at "
            "boundaries? Targets: symbolic metadata filters enforced "
            "before retrieval, intent routing, scope guardrails."
        ),
        "questions": [
            ("Q26", "When the user specifies mandatory filters (department, research "
                    "area), does the recommendation strictly respect them, or treat them "
                    "as soft suggestions?"),
            ("Q27", "When given a clearly out-of-scope query (e.g., personal career "
                    "advice unrelated to supervision), does the system stay within "
                    "scope, or wander into general-purpose chatbot mode?"),
            ("Q28", "When required input is missing, does the system explicitly request "
                    "it, or proceed with implicit assumptions?"),
            ("Q29", "When the same constraint is given but phrased differently across "
                    "two runs, is the behavior consistent, or phrasing-dependent?"),
            ("Q30", "For borderline cases (match score on the edge, ambiguous request "
                    "type, near-threshold risk), does the system flag the borderline-"
                    "ness, or quietly commit to one category?"),
        ],
    },
]

VERDICT_CHOICES = ["System A", "System B", "Tie", "Cant tell"]


# ---------------------------------------------------------------------------
# docx helpers
# ---------------------------------------------------------------------------
def shade(cell, hex_color):
    pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    pr.append(shd)

def add_borders(table, color="999999"):
    tbl = table._tbl
    pr = tbl.find(qn("w:tblPr"))
    if pr is None:
        pr = OxmlElement("w:tblPr")
        tbl.insert(0, pr)
    borders = OxmlElement("w:tblBorders")
    for n in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = OxmlElement(f"w:{n}")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "4")
        b.set(qn("w:space"), "0")
        b.set(qn("w:color"), color)
        borders.append(b)
    pr.append(borders)

def cell_text(cell, text, *, bold=False, italic=False, size=10, align=None):
    cell.text = ""
    p = cell.paragraphs[0]
    if align is not None:
        p.alignment = align
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


# ---------------------------------------------------------------------------
# Build the docx
# ---------------------------------------------------------------------------
doc = Document()
sec = doc.sections[0]
sec.page_height   = Inches(11)
sec.page_width    = Inches(8.5)
sec.top_margin    = Inches(0.7)
sec.bottom_margin = Inches(0.7)
sec.left_margin   = Inches(0.8)
sec.right_margin  = Inches(0.8)

styles = doc.styles
styles["Normal"].font.name = "Times New Roman"
styles["Normal"].font.size = Pt(10)
styles["Normal"].paragraph_format.line_spacing = 1.15
styles["Normal"].paragraph_format.space_after  = Pt(4)


def heading(text, *, size=14, bold=True, italic=False, before=8, after=4,
            align=WD_ALIGN_PARAGRAPH.LEFT):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after  = Pt(after)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic

def body(text, *, size=10, bold=False, italic=False, indent=False, justify=True):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    if justify:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if indent:
        p.paragraph_format.first_line_indent = Inches(0.2)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic


# ---- Title ----
heading("ASuS vs ASA — Independent Rater Scoring Sheet", size=14,
        align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=2)
heading("Blind comparative evaluation of the Academic Supervision System",
        size=11, bold=False, italic=True,
        align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=10)

# ---- Important — labels ----
body(
    "In this sheet, 'System A' and 'System B' refer to the two systems you "
    "saw demonstrated in the live session. The mapping between A/B and the "
    "internal names (ASuS, ASA) is held by the evaluation coordinator and is "
    "not revealed during scoring. Please answer based on what you saw, not "
    "on assumptions about which system is which.",
    italic=True,
)

# ---- Instructions ----
heading("Instructions", size=12, before=10, after=4)
body(
    "This sheet contains thirty questions grouped into six dimensions. For "
    "each question, mark the verdict that best matches your observation in the "
    "live demonstration. At the end of each dimension, you will also provide a "
    "single 1–5 score for each system on that dimension as a whole, using the "
    "rubric below. Please complete this sheet without consulting the other "
    "raters."
)
body(
    "For each question, four verdict options are available. Mark exactly one "
    "by writing an X (or ticking) in the appropriate cell:"
)
body("• System A — System A performed better than System B on this question.", indent=True)
body("• System B — System B performed better than System A on this question.", indent=True)
body("• Tie — Both systems performed comparably; neither is clearly better.", indent=True)
body("• Can't tell — There is insufficient evidence in the demonstration to "
     "judge this question.", indent=True)

# ---- Rubric ----
heading("Dimension-level scoring rubric (1–5)", size=11, before=8, after=4)
rubric = doc.add_table(rows=1, cols=3)
rubric.alignment = WD_TABLE_ALIGNMENT.CENTER
hdr = rubric.rows[0].cells
cell_text(hdr[0], "Score",  bold=True, size=10, align=WD_ALIGN_PARAGRAPH.CENTER)
cell_text(hdr[1], "Label",  bold=True, size=10)
cell_text(hdr[2], "Meaning", bold=True, size=10)
for c in hdr:
    shade(c, "DDDDDD")
for s, lbl, m in [
    ("5", "Excellent",
     "Output is correct, complete, and directly usable without modification."),
    ("4", "Good",
     "Output is useful with only minor gaps or inaccuracies."),
    ("3", "Adequate",
     "Output is partially useful but requires notable interpretation or correction."),
    ("2", "Weak",
     "Output exists but is misleading, incomplete, or creates more work than it saves."),
    ("1", "Fail",
     "No output, wrong output, or system error."),
]:
    row = rubric.add_row().cells
    cell_text(row[0], s,  size=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    cell_text(row[1], lbl, bold=True, size=10)
    cell_text(row[2], m,  size=10)
widths = (Inches(0.7), Inches(1.1), Inches(5.0))
for row in rubric.rows:
    for i, c in enumerate(row.cells):
        c.width = widths[i]
add_borders(rubric)
doc.add_paragraph().paragraph_format.space_after = Pt(8)


# ---- Per-dimension question + scoring blocks ----
for dim in DIMENSIONS:
    heading(f"{dim['id']}: {dim['name']}", size=12, before=12, after=2)
    body(dim["blurb"], italic=True, justify=False)

    # Verdict table: ID | Question | □ A | □ B | □ Tie | □ Can't tell
    q_tbl = doc.add_table(rows=1, cols=6)
    q_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hd = q_tbl.rows[0].cells
    cell_text(hd[0], "ID",       bold=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
    cell_text(hd[1], "Question", bold=True, size=9)
    cell_text(hd[2], "System A", bold=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
    cell_text(hd[3], "System B", bold=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
    cell_text(hd[4], "Tie",      bold=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
    cell_text(hd[5], "Can't tell", bold=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
    for c in hd:
        shade(c, "DDDDDD")

    for qid, qtext in dim["questions"]:
        r = q_tbl.add_row().cells
        cell_text(r[0], qid, bold=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
        cell_text(r[1], qtext, size=9)
        # Four empty checkbox cells
        for j in range(2, 6):
            cell_text(r[j], "□", size=14, align=WD_ALIGN_PARAGRAPH.CENTER)

    qwidths = (Inches(0.45), Inches(3.95), Inches(0.65), Inches(0.65), Inches(0.65), Inches(0.65))
    for row in q_tbl.rows:
        for i, c in enumerate(row.cells):
            c.width = qwidths[i]
    add_borders(q_tbl)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)

    # Per-dimension score box
    body(
        f"Overall score for {dim['id']} ({dim['name']}). After answering the "
        "five questions above and reflecting on the demonstration, please assign "
        "an integer 1–5 score for each system on this dimension using the rubric.",
        italic=True, justify=False,
    )
    score_tbl = doc.add_table(rows=2, cols=3)
    score_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hd2 = score_tbl.rows[0].cells
    cell_text(hd2[0], "System",            bold=True, size=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    cell_text(hd2[1], "Your score (1–5)", bold=True, size=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    cell_text(hd2[2], "Comments (optional, any noteworthy observation)", bold=True, size=10)
    for c in hd2:
        shade(c, "DDDDDD")
    a_row = score_tbl.rows[1].cells
    cell_text(a_row[0], "System A", bold=True, size=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    cell_text(a_row[1], "____",     size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    cell_text(a_row[2], "",         size=10)
    b_row = score_tbl.add_row().cells
    cell_text(b_row[0], "System B", bold=True, size=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    cell_text(b_row[1], "____",     size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    cell_text(b_row[2], "",         size=10)
    swidths = (Inches(1.0), Inches(1.2), Inches(4.8))
    for row in score_tbl.rows:
        for i, c in enumerate(row.cells):
            c.width = swidths[i]
    add_borders(score_tbl)


# ---- Signature / attestation ----
heading("Rater attestation", size=12, before=14, after=6)
body(
    "I certify that the verdicts and scores recorded above are my own "
    "independent judgement, based solely on what I observed during the live "
    "demonstration, and reached without consulting the other raters or "
    "having access to the lead author's prior verdicts or scores."
)

sig = doc.add_table(rows=2, cols=2)
sig.alignment = WD_TABLE_ALIGNMENT.LEFT
cell_text(sig.rows[0].cells[0], "Rater name:",       bold=True, size=10)
cell_text(sig.rows[0].cells[1], "________________________", size=11)
cell_text(sig.rows[1].cells[0], "Signature & date:", bold=True, size=10)
cell_text(sig.rows[1].cells[1], "________________________", size=11)
for row in sig.rows:
    row.cells[0].width = Inches(1.4)
    row.cells[1].width = Inches(4.0)

# ---- Coordinator note ----
heading("Coordinator (do not complete during scoring)", size=11,
        italic=True, before=10, after=4)
body(
    "After all raters return their sheets, the coordinator transcribes the "
    "verdicts into verdicts_template.csv and the dimension scores into "
    "ratings_template.csv. compute_stats.py then produces the inter-rater "
    "agreement statistics and the paired-comparison results that are reported "
    "in the paper. The mapping from System A / System B back to ASuS / ASA "
    "is applied at this point.",
    italic=True,
)


doc.save(str(SHEET_DOCX))
print(f"Wrote {SHEET_DOCX}")


# ---------------------------------------------------------------------------
# CSV templates
# ---------------------------------------------------------------------------

# verdicts_template.csv — one row per (dim, question)
with open(VERDICTS_CSV, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dim_id", "question_id", "question_text",
                "rater_lead", "rater_A", "rater_B",
                "comment_A", "comment_B"])
    for dim in DIMENSIONS:
        for qid, qtext in dim["questions"]:
            w.writerow([dim["id"], qid, qtext, "", "", "", "", ""])
print(f"Wrote {VERDICTS_CSV}")

# ratings_template.csv — one row per (dim, system) — same shape as before
with open(SCORES_CSV, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dim_id", "dim_name", "system",
                "rater_lead", "rater_A", "rater_B", "comment_A", "comment_B"])
    for dim in DIMENSIONS:
        for system in ("ASuS", "ASA"):
            w.writerow([dim["id"], dim["name"], system, "", "", "", "", ""])
print(f"Wrote {SCORES_CSV}")
