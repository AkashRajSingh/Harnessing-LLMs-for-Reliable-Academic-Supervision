"""Module 1: hybrid symbolic-semantic professor matching via Chroma + OpenAI embeddings."""

from __future__ import annotations

import datetime
import logging
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

from unified_state import AcademicSupervisionState, MatchingOutput, append_audit

# ---------------------------------------------------------------------------
# Module logger
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REQUIRED_CSV_COLUMNS: List[str] = [
    "professor_id",
    "professor_name",
    "department",
    "research_areas",
    "research_papers",
    "paper_titles",
    "ongoing_projects",
]

MAX_MATCHED_PROFESSORS: int = 10
DEFAULT_EMBEDDING_MODEL: str = "text-embedding-3-small"
DEFAULT_CHROMA_PERSIST_DIR: str = "./chroma_matching_db"
DEFAULT_COLLECTION_NAME: str = "professor_profiles"


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """Lowercase, strip special chars, collapse whitespace."""
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s,;.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def safe_str(value: Any, default: str = "not specified") -> str:
    """Safely convert a value to string, handling NaN/None."""
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    if value is None:
        return default
    return str(value).strip() or default


def build_profile_text(row: pd.Series) -> str:
    """
    Build a rich embedding-ready text from ALL professor details:
    name, department, research areas, published papers, ongoing projects.
    """
    parts = {
        "Name":             safe_str(row.get("professor_name")),
        "Department":       safe_str(row.get("department")),
        "Research areas":   safe_str(row.get("research_areas")),
        "Number of papers": safe_str(row.get("research_papers"), default="0"),
        "Paper titles":     safe_str(row.get("paper_titles")),
        "Ongoing projects": safe_str(row.get("ongoing_projects")),
    }
    raw = ". ".join(f"{k}: {v}" for k, v in parts.items()) + "."
    return normalize_text(raw)


# ---------------------------------------------------------------------------
# CSV helpers — extract unique dropdown values
# ---------------------------------------------------------------------------


def get_unique_departments(df: pd.DataFrame) -> List[str]:
    """
    Extract the set of unique departments from the CSV for the UI dropdown.
    Returns sorted list of unique, non-empty department names.
    """
    depts = df["department"].dropna().astype(str).str.strip()
    return sorted(set(d for d in depts if d and d.lower() != "not specified"))


def get_unique_research_areas(df: pd.DataFrame) -> List[str]:
    """
    Extract the set of unique research areas from the CSV for the UI dropdown.
    Research areas may be comma/semicolon separated within a single cell,
    so we split and flatten.  Returns sorted list of unique, non-empty areas.
    """
    all_areas: set = set()
    for raw in df["research_areas"].dropna().astype(str):
        # Split on comma or semicolon
        for area in re.split(r"[;,]", raw):
            area = area.strip()
            if area and area.lower() != "not specified":
                all_areas.add(area)
    return sorted(all_areas)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_professors(csv_path: str) -> pd.DataFrame:
    """Load and validate the professor CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Professor CSV not found: {csv_path}")

    df = pd.read_csv(path)
    missing_cols = [c for c in REQUIRED_CSV_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Professor CSV missing required columns: {missing_cols}")

    str_cols = ["professor_name", "department", "research_areas", "paper_titles", "ongoing_projects"]
    for col in str_cols:
        df[col] = df[col].fillna("").astype(str)

    df["research_papers"] = (
        pd.to_numeric(df["research_papers"], errors="coerce").fillna(0).astype(int)
    )
    df["profile_text"] = df.apply(build_profile_text, axis=1)
    logger.info("Loaded %d professors from '%s'.", len(df), csv_path)
    return df


# ---------------------------------------------------------------------------
# Vector store — build once, reload on subsequent starts
# ---------------------------------------------------------------------------


def build_or_load_vector_store(
    df: pd.DataFrame,
    embeddings: OpenAIEmbeddings,
    persist_dir: str,
    collection_name: str,
) -> Chroma:
    """Return a Chroma vector store backed by a local on-disk collection."""
    chroma_path = Path(persist_dir)
    collection_exists = (chroma_path / "chroma.sqlite3").exists()

    # Schema version — bump this when the metadata format changes to force
    # a rebuild of the Chroma collection on next startup.
    _SCHEMA_VERSION = 3  # v3: added research_areas_list array field
    _version_file = chroma_path / ".schema_version"

    if collection_exists:
        # Check schema version — force rebuild if outdated
        stored_version = 0
        try:
            if _version_file.exists():
                stored_version = int(_version_file.read_text().strip())
        except (ValueError, OSError):
            stored_version = 0

        if stored_version < _SCHEMA_VERSION:
            logger.info(
                "Chroma schema version %d < %d — forcing full rebuild.",
                stored_version, _SCHEMA_VERSION,
            )
            shutil.rmtree(persist_dir, ignore_errors=True)
            collection_exists = False

    if collection_exists:
        try:
            store = Chroma(
                collection_name    = collection_name,
                embedding_function = embeddings,
                persist_directory  = persist_dir,
            )
            existing_count = store._collection.count()
            logger.info(
                "Chroma collection loaded from disk: %d profiles in '%s'.",
                existing_count, persist_dir,
            )
            if existing_count < len(df):
                logger.info(
                    "CSV has %d professors but Chroma has %d — rebuilding.",
                    len(df), existing_count,
                )
                collection_exists = False
        except Exception as e:
            logger.warning(
                "Chroma collection at '%s' is incompatible (%s) — rebuilding.",
                persist_dir, e,
            )
            shutil.rmtree(persist_dir, ignore_errors=True)
            collection_exists = False

    if not collection_exists:
        # Wipe stale directory if it exists
        if chroma_path.exists():
            shutil.rmtree(persist_dir, ignore_errors=True)

        documents = [
            Document(
                page_content = row["profile_text"],
                metadata = {
                    "professor_id":     int(row["professor_id"]),
                    "professor_name":   str(row["professor_name"]),
                    "department":       str(row["department"]).strip().lower(),
                    "research_areas":   str(row["research_areas"]).strip().lower(),
                    "research_areas_list": [
                        a.strip().lower()
                        for a in re.split(r"[;,]", str(row["research_areas"]))
                        if a.strip()
                    ] or ["not specified"],
                    "ongoing_projects": str(row["ongoing_projects"]),
                    "research_papers":  int(row["research_papers"]),
                    "paper_titles":     str(row["paper_titles"]),
                },
            )
            for _, row in df.iterrows()
        ]
        store = Chroma.from_documents(
            documents        = documents,
            embedding        = embeddings,
            collection_name  = collection_name,
            persist_directory = persist_dir,
        )
        logger.info(
            "Chroma collection built: %d profiles → persisted to '%s'.",
            len(documents), persist_dir,
        )

        # Write schema version marker so future runs know this format
        try:
            _version_file.write_text(str(_SCHEMA_VERSION))
        except OSError:
            pass  # non-critical

    return store


# ---------------------------------------------------------------------------
# Metadata filter builder
# ---------------------------------------------------------------------------


def build_chroma_metadata_filter(
    departments: List[str],
    research_areas: List[str],
    excluded_ids: set,
) -> Optional[dict]:
    """Build a Chroma metadata filter dict using $and / $or / $contains / $nin."""
    conditions: List[dict] = []

    # Department filter: OR across selected departments
    if departments:
        dept_lower = [d.strip().lower() for d in departments if d.strip()]
        if dept_lower:
            if len(dept_lower) == 1:
                conditions.append({
                    "department": {"$eq": dept_lower[0]}
                })
            else:
                conditions.append({
                    "$or": [{"department": {"$eq": d}} for d in dept_lower]
                })

    # Research area filter: OR across selected areas
    # research_areas_list is stored as an array in Chroma metadata,
    # so $contains checks if the array includes the value.
    if research_areas:
        area_lower = [a.strip().lower() for a in research_areas if a.strip()]
        if area_lower:
            if len(area_lower) == 1:
                conditions.append({
                    "research_areas_list": {"$contains": area_lower[0]}
                })
            else:
                conditions.append({
                    "$or": [{"research_areas_list": {"$contains": a}} for a in area_lower]
                })

    # Exclusion filter: remove rejected professors
    if excluded_ids:
        conditions.append({
            "professor_id": {"$nin": list(excluded_ids)}
        })

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


# ---------------------------------------------------------------------------
# MatchingResources — startup container
# ---------------------------------------------------------------------------


class MatchingResources:
    """Holds all resources that are expensive to initialize."""

    def __init__(
        self,
        csv_path:        str = "professors.csv",
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        chroma_dir:      str = DEFAULT_CHROMA_PERSIST_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        device:          str = "cpu",
    ) -> None:
        self.embedding_model = embedding_model

        # 1. Load professor DataFrame
        self.df_professors: pd.DataFrame = load_professors(csv_path)

        # 2. Extract unique values for dropdowns
        self.unique_departments: List[str] = get_unique_departments(self.df_professors)
        self.unique_research_areas: List[str] = get_unique_research_areas(self.df_professors)

        # 3. OpenAI embedding model
        self.embeddings: OpenAIEmbeddings = OpenAIEmbeddings(
            model = embedding_model,
        )

        # 4. Chroma vector store (persisted to disk — load or build)
        self.vector_store: Chroma = build_or_load_vector_store(
            df              = self.df_professors,
            embeddings      = self.embeddings,
            persist_dir     = chroma_dir,
            collection_name = collection_name,
        )

        logger.info(
            "MatchingResources initialised. %d professors, %d departments, %d research areas.",
            len(self.df_professors),
            len(self.unique_departments),
            len(self.unique_research_areas),
        )


# ---------------------------------------------------------------------------
# Node factory
# ---------------------------------------------------------------------------


def make_matching_node(resources: MatchingResources):
    """Return a LangGraph-compatible matching node bound to the given resources."""

    def matching_node(state: AcademicSupervisionState) -> dict:
        run_id    = str(uuid.uuid4())[:8]
        timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

        # ── Step 1: Read inputs ──────────────────────────────────────────────
        raw_query: str = state.get("query") or state.get("message_text") or ""
        if not raw_query.strip():
            logger.error("matching_node [%s]: empty query.", run_id)
            return {
                "error": "matching_node: no research idea found in state.",
                "audit_trace": append_audit(state, "matching_node_error", {
                    "run_id": run_id, "reason": "empty_query",
                }),
            }

        normalized_query = normalize_text(raw_query)

        # Selected departments and research areas (from UI multi-select dropdowns)
        selected_departments: List[str] = [
            d.strip() for d in (state.get("preferred_departments") or [])
            if d and d.strip()
        ]
        selected_research_areas: List[str] = [
            a.strip() for a in (state.get("preferred_research_areas") or [])
            if a and a.strip()
        ]

        # Excluded professor IDs (previously rejected)
        excluded_ids: set = set(
            int(x) for x in (state.get("excluded_professor_ids") or [])
        )

        logger.info(
            "matching_node [%s]: query='%s' depts=%s areas=%s excluded=%s",
            run_id, raw_query[:80], selected_departments,
            selected_research_areas, excluded_ids,
        )

        # ── Step 2: Build metadata filter ────────────────────────────────────
        chroma_filter = build_chroma_metadata_filter(
            departments    = selected_departments,
            research_areas = selected_research_areas,
            excluded_ids   = excluded_ids,
        )

        # ── Step 3: Similarity search on filtered pool ───────────────────────
        # We ask Chroma for a generous number of results, then cap at 10.
        # The metadata filter ensures only symbolically-matching professors
        # are scored.
        fetch_k = len(resources.df_professors)  # search full filtered space

        try:
            chroma_results: List[tuple] = (
                resources.vector_store
                .similarity_search_with_relevance_scores(
                    query  = normalized_query,
                    k      = fetch_k,
                    filter = chroma_filter,
                )
            )
        except Exception as exc:
            logger.error("matching_node [%s]: Chroma search failed: %s", run_id, exc)
            return {
                "error": f"matching_node: vector search failed — {exc}",
                "audit_trace": append_audit(state, "matching_node_error", {
                    "run_id": run_id, "reason": "chroma_search_failed",
                    "exception": str(exc),
                }),
            }

        # ── Build filtered_professors list ───────────────────────────────────
        # All professors returned by the metadata-filtered Chroma query
        filtered_professors: List[Dict[str, Any]] = []
        for doc, score in chroma_results:
            pid = doc.metadata.get("professor_id")
            # Belt-and-suspenders: skip any excluded ID that leaked through
            if pid is not None and int(pid) in excluded_ids:
                continue
            filtered_professors.append({
                "professor_id":     pid,
                "professor_name":   doc.metadata.get("professor_name", ""),
                "department":       doc.metadata.get("department", ""),
                "research_areas":   doc.metadata.get("research_areas", ""),
                "paper_titles":     doc.metadata.get("paper_titles", ""),
                "ongoing_projects": doc.metadata.get("ongoing_projects", ""),
                "research_papers":  doc.metadata.get("research_papers", 0),
                "similarity_score": round(float(score), 6),
            })

        n_filtered = len(filtered_professors)
        logger.info(
            "matching_node [%s]: Chroma returned %d filtered professors.",
            run_id, n_filtered,
        )

        # ── Step 4: Top 10 matched_professors ────────────────────────────────
        # filtered_professors is already sorted by Chroma (highest similarity first).
        # Take top MAX_MATCHED_PROFESSORS (10).
        matched_professors: List[Dict[str, Any]] = []
        for rank, prof in enumerate(filtered_professors[:MAX_MATCHED_PROFESSORS], start=1):
            matched_professors.append({**prof, "rank": rank})

        # ── Step 5: Handle empty results → prompt to change direction ────────
        if not matched_professors:
            logger.warning(
                "matching_node [%s]: no professors found after filtering. "
                "Prompting student to change research direction.", run_id,
            )
            matching_output: MatchingOutput = {
                "top_matches":          [],
                "professor_pool":       [],
                "matched_professors":   [],
                "filtered_professors":  [],
                "current_application":  {},
                "audit_trace": {
                    "run_id":                    run_id,
                    "timestamp_utc":             timestamp,
                    "original_query":            raw_query,
                    "normalized_query":          normalized_query,
                    "embedding_model":           resources.embedding_model,
                    "selected_departments":      selected_departments,
                    "selected_research_areas":   selected_research_areas,
                    "excluded_professor_ids":    list(excluded_ids),
                    "n_professors_total":        len(resources.df_professors),
                    "n_filtered":                0,
                    "n_matched":                 0,
                    "reason":                    "no_professors_found",
                },
            }
            existing_mo = dict(state.get("module_outputs") or {})
            updated_mo  = {**existing_mo, "matching": matching_output}
            return {
                "module_outputs":    updated_mo,
                "professor_profile": {},
                "final_answer": (
                    "No professors are available for your selected research area "
                    "and department combination. Please change your research "
                    "direction or select different departments/research areas "
                    "to find a suitable supervisor."
                ),
                "audit_trace": append_audit(state, "matching_node_empty_pool", {
                    "run_id": run_id,
                    "reason": "no_professors_found",
                    "n_excluded": len(excluded_ids),
                    "selected_departments": selected_departments,
                    "selected_research_areas": selected_research_areas,
                }),
            }

        # ── Step 6: Auto-apply to rank #1 ────────────────────────────────────
        current_application = matched_professors[0]

        matching_output: MatchingOutput = {
            "top_matches":          matched_professors,         # backward compat
            "professor_pool":       matched_professors,         # backward compat
            "matched_professors":   matched_professors,         # new: the top-10 list
            "filtered_professors":  filtered_professors,        # new: full filtered pool
            "current_application":  current_application,        # new: who we're applying to
            "audit_trace": {
                "run_id":                    run_id,
                "timestamp_utc":             timestamp,
                "original_query":            raw_query,
                "normalized_query":          normalized_query,
                "embedding_model":           resources.embedding_model,
                "selected_departments":      selected_departments,
                "selected_research_areas":   selected_research_areas,
                "excluded_professor_ids":    list(excluded_ids),
                "n_professors_total":        len(resources.df_professors),
                "n_filtered":                n_filtered,
                "n_matched":                 len(matched_professors),
                "applied_to":               current_application["professor_name"],
                "applied_to_score":         current_application["similarity_score"],
                "similarity_scores": {
                    m["professor_name"]: m["similarity_score"]
                    for m in matched_professors
                },
                "pipeline_steps": [
                    "1_read_student_inputs",
                    "2_build_metadata_filter",
                    "3_chroma_similarity_search_on_filtered_pool",
                    "4_cap_at_10_matched_professors",
                    "5_auto_apply_to_rank_1",
                ],
            },
        }

        # ── Preserve existing module outputs ─────────────────────────────────
        existing_mo = dict(state.get("module_outputs") or {})
        updated_mo  = {**existing_mo, "matching": matching_output}

        # ── Promote rank #1 to professor_profile ─────────────────────────────
        promoted = current_application

        updated_audit = append_audit(state, "matching_node_complete", {
            "run_id":                   run_id,
            "original_query":           raw_query,
            "n_excluded":               len(excluded_ids),
            "n_filtered":               n_filtered,
            "n_matched":                len(matched_professors),
            "applied_to":               current_application["professor_name"],
            "applied_to_score":         current_application["similarity_score"],
        })

        logger.info(
            "matching_node [%s]: filtered=%d → matched=%d → applying to: %s (%.4f)",
            run_id, n_filtered, len(matched_professors),
            current_application["professor_name"],
            current_application["similarity_score"],
        )

        return {
            "module_outputs":    updated_mo,
            "professor_profile": promoted,
            "audit_trace":       updated_audit,
        }

    return matching_node


# ---------------------------------------------------------------------------
# Convenience builder
# ---------------------------------------------------------------------------


def build_default_matching_node(
    csv_path:        str = "professors.csv",
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    chroma_dir:      str = DEFAULT_CHROMA_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    device:          str = "cpu",
):
    """Convenience wrapper: create MatchingResources and return the bound node."""
    resources = MatchingResources(
        csv_path        = csv_path,
        embedding_model = embedding_model,
        chroma_dir      = chroma_dir,
        collection_name = collection_name,
        device          = device,
    )
    return make_matching_node(resources), resources
