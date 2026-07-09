"""SQLite layer for users, students, professors, supervisions, requests, roadmap versions, risks, and the audit log."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DDL — executed once on first connection
# ---------------------------------------------------------------------------

_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- ── Users (authentication stub) ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS users (
    user_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    username    TEXT    NOT NULL UNIQUE,
    role        TEXT    NOT NULL CHECK(role IN ('student', 'professor', 'admin')),
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

-- ── Students ─────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS students (
    student_id          INTEGER PRIMARY KEY,
    user_id             INTEGER REFERENCES users(user_id),
    name                TEXT,
    degree              TEXT,
    year                INTEGER,
    gpa                 REAL,
    tools_known         TEXT,      -- JSON array
    research_interest   TEXT,      -- free-text topic / area of interest
    preferred_departments TEXT,  -- JSON array of department names for matching filter
    profile_json        TEXT,      -- full student_profile dict as JSON
    -- Supervision lifecycle
    supervision_status  TEXT    NOT NULL DEFAULT 'unmatched'
                                CHECK(supervision_status IN
                                      ('unmatched','pending','matched','active')),
    matching_approved   INTEGER NOT NULL DEFAULT 0,   -- 0/1 boolean
    professor_id        INTEGER REFERENCES professors(professor_id),
    -- Risk signals (latest values; updated after every risk run)
    attendance_rate         REAL,
    days_until_deadline     INTEGER,
    days_delayed            INTEGER,
    pending_count           INTEGER,
    interactions_per_week   REAL,
    updated_at          TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

-- ── Professors ────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS professors (
    professor_id    INTEGER PRIMARY KEY,
    user_id         INTEGER REFERENCES users(user_id),
    name            TEXT,
    department      TEXT,
    research_areas  TEXT,
    paper_titles    TEXT,
    ongoing_projects TEXT,
    research_papers INTEGER DEFAULT 0,
    max_students    INTEGER NOT NULL DEFAULT 10,  -- capacity limit
    profile_json    TEXT,      -- full professor_profile dict as JSON
    updated_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

-- ── Professor pool per student ────────────────────────────────────────────────
-- Stores the ranked list of candidate professors produced by the matching engine
-- for each student search. Entries persist across sessions so that when a
-- professor rejects a student the next candidate can be contacted automatically.
CREATE TABLE IF NOT EXISTS professor_pool (
    pool_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id       INTEGER NOT NULL REFERENCES students(student_id),
    professor_id     INTEGER NOT NULL REFERENCES professors(professor_id),
    rank             INTEGER NOT NULL,            -- 1 = best match
    similarity_score REAL,
    status           TEXT NOT NULL DEFAULT 'available'
                     CHECK(status IN ('available','contacted','rejected','accepted')),
    created_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    updated_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    UNIQUE(student_id, professor_id)
);
CREATE INDEX IF NOT EXISTS idx_pool_student
    ON professor_pool(student_id, rank);

-- ── Supervision pairs ─────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS supervision (
    supervision_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id      INTEGER NOT NULL REFERENCES students(student_id),
    professor_id    INTEGER NOT NULL REFERENCES professors(professor_id),
    status          TEXT    NOT NULL DEFAULT 'pending'
                            CHECK(status IN ('pending','active','ended')),
    matched_at      TEXT,
    approved_at     TEXT,
    ended_at        TEXT,
    UNIQUE(student_id, professor_id)
);

-- ── Chat messages ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS chat_messages (
    message_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id  INTEGER NOT NULL REFERENCES students(student_id),
    thread_id   TEXT    NOT NULL,
    role        TEXT    NOT NULL CHECK(role IN ('student','assistant','system','professor')),
    content     TEXT    NOT NULL,
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_chat_student_thread
    ON chat_messages(student_id, thread_id);

-- ── Student requests ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS requests (
    request_id      TEXT    PRIMARY KEY,   -- REQ-XXXXXXXX from Module 3
    student_id      INTEGER NOT NULL REFERENCES students(student_id),
    professor_id    INTEGER REFERENCES professors(professor_id),
    thread_id       TEXT,
    request_type    TEXT    CHECK(request_type IN ('technical','operational','none')),
    priority        TEXT    CHECK(priority IN ('high','medium','low')),
    message_text    TEXT,
    resolved        INTEGER NOT NULL DEFAULT 0,   -- 0/1
    email_status    TEXT,
    created_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    resolved_at     TEXT
);
CREATE INDEX IF NOT EXISTS idx_requests_student
    ON requests(student_id, resolved);

-- ── Roadmaps ──────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS roadmaps (
    roadmap_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id      INTEGER NOT NULL REFERENCES students(student_id),
    professor_id    INTEGER REFERENCES professors(professor_id),
    roadmap_json    TEXT    NOT NULL,   -- full RoadmapOutput dict as JSON
    roadmap_version INTEGER NOT NULL DEFAULT 1,
    judge_score     REAL,
    human_approved  INTEGER NOT NULL DEFAULT 0,
    approved_at     TEXT,
    created_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

-- ── Risk assessments ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS risk_assessments (
    assessment_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id      INTEGER NOT NULL REFERENCES students(student_id),
    professor_id    INTEGER REFERENCES professors(professor_id),
    thread_id       TEXT,
    risk_level      TEXT    CHECK(risk_level IN ('low','medium','high')),
    raw_risk_score  REAL,
    risk_reason     TEXT,
    risk_flags      TEXT,   -- JSON array
    score_breakdown TEXT,   -- JSON object
    created_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_risk_student
    ON risk_assessments(student_id, created_at DESC);

-- ── Pending approvals (HITL) ─────────────────────────────────────────────────
-- Stores items that need human (professor) approval before the workflow can
-- advance.  Each row represents one paused approval step.
CREATE TABLE IF NOT EXISTS pending_approvals (
    approval_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id      INTEGER NOT NULL REFERENCES students(student_id),
    professor_id    INTEGER REFERENCES professors(professor_id),
    thread_id       TEXT,
    approval_type   TEXT    NOT NULL
                            CHECK(approval_type IN (
                                'roadmap',
                                'report_category',
                                'report_summary',
                                'matching'
                            )),
    status          TEXT    NOT NULL DEFAULT 'pending'
                            CHECK(status IN ('pending','approved','rejected')),
    payload_json    TEXT,       -- JSON: the item to be reviewed (roadmap, summary, etc.)
    response_json   TEXT,       -- JSON: professor's response (remarks, override, etc.)
    created_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    resolved_at     TEXT
);
CREATE INDEX IF NOT EXISTS idx_pending_approvals_student
    ON pending_approvals(student_id, approval_type, status);

-- ── Rejected research ideas ───────────────────────────────────────────────────
-- Tracks research ideas for which a student exhausted their entire professor
-- pool (every matched professor declined).  On re-submission of the same idea
-- the student is blocked immediately rather than being looped back through the
-- same empty search.
CREATE TABLE IF NOT EXISTS rejected_ideas (
    idea_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id  INTEGER NOT NULL REFERENCES students(student_id),
    idea_text   TEXT    NOT NULL,
    idea_hash   TEXT    NOT NULL,   -- SHA-256 hex of normalised idea_text
    rejected_by TEXT    NOT NULL,   -- JSON array of professor names who declined
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    UNIQUE(student_id, idea_hash)
);
CREATE INDEX IF NOT EXISTS idx_rejected_ideas_student
    ON rejected_ideas(student_id);

-- ── Audit log ─────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS audit_log (
    log_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id   TEXT,
    student_id  INTEGER,
    step        TEXT,
    detail_json TEXT,
    logged_at   TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_audit_thread
    ON audit_log(thread_id, logged_at DESC);

-- Approved report summaries delivered to the professor for scoring/remarks
CREATE TABLE IF NOT EXISTS professor_report_inbox (
    inbox_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    report_id      TEXT    UNIQUE,
    student_id     INTEGER NOT NULL,
    professor_id   INTEGER NOT NULL,
    report_title   TEXT,
    category       TEXT,
    final_summary  TEXT,
    summary_json   TEXT,
    status         TEXT    NOT NULL DEFAULT 'pending', -- pending | scored
    created_at     TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_prof_inbox_prof
    ON professor_report_inbox(professor_id, status);

-- Professor's score + remarks on an inbox item (consumed by risk_assessment)
CREATE TABLE IF NOT EXISTS report_scores (
    score_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    report_id    TEXT,
    student_id   INTEGER NOT NULL,
    professor_id INTEGER NOT NULL,
    score        INTEGER NOT NULL,   -- 1..10
    remarks      TEXT,
    created_at   TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_report_scores_student
    ON report_scores(student_id, created_at DESC);
"""


# ---------------------------------------------------------------------------
# AcademicDB — main interface
# ---------------------------------------------------------------------------

class AcademicDB:
    """Thin wrapper around a SQLite connection."""

    def __init__(self, db_path: str = "./academic_supervision.db") -> None:
        self.db_path = str(Path(db_path).resolve())
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        logger.info("AcademicDB ready: %s", self.db_path)

    # ── Connection context manager ────────────────────────────────────────────

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(_DDL)
            # ── Migration: add max_students column to professors ───────────────
            try:
                conn.execute("ALTER TABLE professors ADD COLUMN max_students INTEGER NOT NULL DEFAULT 10")
                logger.info("Migration: added max_students column to professors.")
            except Exception:
                pass  # column already exists
            # ── Migration: add preferred_departments column to students ────────
            try:
                conn.execute("ALTER TABLE students ADD COLUMN preferred_departments TEXT")
                logger.info("Migration: added preferred_departments column to students.")
            except Exception:
                pass  # column already exists
            # ── Migration: create rejected_ideas table if missing ─────────────
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS rejected_ideas (
                    idea_id     INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id  INTEGER NOT NULL REFERENCES students(student_id),
                    idea_text   TEXT    NOT NULL,
                    idea_hash   TEXT    NOT NULL,
                    rejected_by TEXT    NOT NULL,
                    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
                    UNIQUE(student_id, idea_hash)
                );
                CREATE INDEX IF NOT EXISTS idx_rejected_ideas_student
                    ON rejected_ideas(student_id);
            """)
            # ── Migration: ensure chat_messages accepts 'professor' role ──────
            # SQLite doesn't support ALTER CHECK, so we recreate the table if
            # the old constraint is in place.  Safe: CREATE TABLE IF NOT EXISTS
            # in _DDL won't recreate it, so we detect and migrate here.
            try:
                conn.execute(
                    "INSERT INTO chat_messages (student_id, thread_id, role, content) "
                    "VALUES (-999, '__migration_test__', 'professor', '__test__')"
                )
                conn.execute(
                    "DELETE FROM chat_messages WHERE student_id = -999 "
                    "AND thread_id = '__migration_test__'"
                )
            except Exception:
                # Old constraint blocks 'professor' — rebuild the table
                logger.info("Migrating chat_messages to allow 'professor' role…")
                conn.executescript("""
                    CREATE TABLE IF NOT EXISTS chat_messages_new (
                        message_id  INTEGER PRIMARY KEY AUTOINCREMENT,
                        student_id  INTEGER NOT NULL,
                        thread_id   TEXT    NOT NULL,
                        role        TEXT    NOT NULL CHECK(role IN ('student','assistant','system','professor')),
                        content     TEXT    NOT NULL,
                        created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
                    );
                    INSERT INTO chat_messages_new (message_id, student_id, thread_id, role, content, created_at)
                        SELECT message_id, student_id, thread_id, role, content, created_at
                        FROM chat_messages;
                    DROP TABLE chat_messages;
                    ALTER TABLE chat_messages_new RENAME TO chat_messages;
                    CREATE INDEX IF NOT EXISTS idx_chat_student_thread
                        ON chat_messages(student_id, thread_id);
                """)

    # ── JSON helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _dumps(obj: Any) -> Optional[str]:
        return json.dumps(obj, ensure_ascii=False) if obj is not None else None

    @staticmethod
    def _loads(text: Optional[str]) -> Any:
        return json.loads(text) if text else None

    # =========================================================================
    # Students
    # =========================================================================

    def upsert_student(
        self,
        student_id:          int,
        *,
        user_id:             Optional[int]   = None,
        name:                Optional[str]   = None,
        degree:              Optional[str]   = None,
        year:                Optional[int]   = None,
        gpa:                 Optional[float] = None,
        tools_known:         Optional[list]  = None,
        research_interest:   Optional[str]   = None,
        preferred_departments: Optional[list] = None,
        profile_json:        Optional[dict]  = None,
        supervision_status:  Optional[str]   = None,
        matching_approved:   Optional[bool]  = None,
        professor_id:        Optional[int]   = None,
        attendance_rate:     Optional[float] = None,
        days_until_deadline: Optional[int]   = None,
        days_delayed:        Optional[int]   = None,
        pending_count:       Optional[int]   = None,
        interactions_per_week: Optional[float] = None,
    ) -> None:
        """Insert or update a student row."""
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO students (
                    student_id, user_id, name, degree, year, gpa,
                    tools_known, research_interest, preferred_departments, profile_json,
                    supervision_status, matching_approved, professor_id,
                    attendance_rate, days_until_deadline, days_delayed,
                    pending_count, interactions_per_week, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    COALESCE(?, 'unmatched'), COALESCE(?, 0), ?,
                    ?, ?, ?,
                    ?, ?, ?
                )
                ON CONFLICT(student_id) DO UPDATE SET
                    user_id              = COALESCE(excluded.user_id,             user_id),
                    name                 = COALESCE(excluded.name,                name),
                    degree               = COALESCE(excluded.degree,              degree),
                    year                 = COALESCE(excluded.year,                year),
                    gpa                  = COALESCE(excluded.gpa,                 gpa),
                    tools_known          = COALESCE(excluded.tools_known,         tools_known),
                    research_interest    = COALESCE(excluded.research_interest,   research_interest),
                    preferred_departments = COALESCE(excluded.preferred_departments, preferred_departments),
                    profile_json         = COALESCE(excluded.profile_json,        profile_json),
                    supervision_status   = COALESCE(excluded.supervision_status,  supervision_status),
                    matching_approved    = COALESCE(excluded.matching_approved,   matching_approved),
                    professor_id         = COALESCE(excluded.professor_id,        professor_id),
                    attendance_rate      = COALESCE(excluded.attendance_rate,     attendance_rate),
                    days_until_deadline  = COALESCE(excluded.days_until_deadline, days_until_deadline),
                    days_delayed         = COALESCE(excluded.days_delayed,        days_delayed),
                    pending_count        = COALESCE(excluded.pending_count,       pending_count),
                    interactions_per_week = COALESCE(excluded.interactions_per_week, interactions_per_week),
                    updated_at           = excluded.updated_at
            """, (
                student_id, user_id, name, degree, year, gpa,
                self._dumps(tools_known), research_interest,
                self._dumps(preferred_departments), self._dumps(profile_json),
                supervision_status, int(matching_approved) if matching_approved is not None else None,
                professor_id,
                attendance_rate, days_until_deadline, days_delayed,
                pending_count, interactions_per_week, now,
            ))

    def get_student(self, student_id: int) -> Optional[dict]:
        """Return a student row as a dict, or None if not found."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM students WHERE student_id = ?", (student_id,)
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["tools_known"]            = self._loads(d.get("tools_known"))
        d["preferred_departments"]  = self._loads(d.get("preferred_departments"))
        d["profile_json"]           = self._loads(d.get("profile_json"))
        d["matching_approved"]      = bool(d.get("matching_approved", 0))
        return d

    def update_supervision_status(
        self,
        student_id:         int,
        supervision_status: str,
        matching_approved:  Optional[bool] = None,
        professor_id:       Optional[int]  = None,
        clear_professor:    bool           = False,
    ) -> None:
        """Advance the student's supervision lifecycle.

        Set clear_professor=True to explicitly NULL out the professor_id column
        (e.g. when rejecting a match request and returning the student to unmatched).
        """
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            if clear_professor:
                conn.execute("""
                    UPDATE students
                    SET supervision_status = ?,
                        matching_approved  = COALESCE(?, matching_approved),
                        professor_id       = NULL,
                        updated_at         = ?
                    WHERE student_id = ?
                """, (
                    supervision_status,
                    int(matching_approved) if matching_approved is not None else None,
                    now, student_id,
                ))
            else:
                conn.execute("""
                    UPDATE students
                    SET supervision_status = ?,
                        matching_approved  = COALESCE(?, matching_approved),
                        professor_id       = COALESCE(?, professor_id),
                        updated_at         = ?
                    WHERE student_id = ?
                """, (
                    supervision_status,
                    int(matching_approved) if matching_approved is not None else None,
                    professor_id, now, student_id,
                ))

    def update_risk_signals(
        self,
        student_id:           int,
        attendance_rate:      Optional[float] = None,
        days_until_deadline:  Optional[int]   = None,
        days_delayed:         Optional[int]   = None,
        pending_count:        Optional[int]   = None,
        interactions_per_week: Optional[float] = None,
    ) -> None:
        """Refresh the latest risk signal values for a student."""
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute("""
                UPDATE students SET
                    attendance_rate       = COALESCE(?, attendance_rate),
                    days_until_deadline   = COALESCE(?, days_until_deadline),
                    days_delayed          = COALESCE(?, days_delayed),
                    pending_count         = COALESCE(?, pending_count),
                    interactions_per_week = COALESCE(?, interactions_per_week),
                    updated_at            = ?
                WHERE student_id = ?
            """, (
                attendance_rate, days_until_deadline, days_delayed,
                pending_count, interactions_per_week, now, student_id,
            ))

    # =========================================================================
    # Professors
    # =========================================================================

    def upsert_professor(
        self,
        professor_id:     int,
        *,
        user_id:          Optional[int]  = None,
        name:             Optional[str]  = None,
        department:       Optional[str]  = None,
        research_areas:   Optional[str]  = None,
        paper_titles:     Optional[str]  = None,
        ongoing_projects: Optional[str]  = None,
        research_papers:  Optional[int]  = None,
        profile_json:     Optional[dict] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO professors (
                    professor_id, user_id, name, department, research_areas,
                    paper_titles, ongoing_projects, research_papers,
                    profile_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(professor_id) DO UPDATE SET
                    user_id          = COALESCE(excluded.user_id,          user_id),
                    name             = COALESCE(excluded.name,             name),
                    department       = COALESCE(excluded.department,       department),
                    research_areas   = COALESCE(excluded.research_areas,   research_areas),
                    paper_titles     = COALESCE(excluded.paper_titles,     paper_titles),
                    ongoing_projects = COALESCE(excluded.ongoing_projects, ongoing_projects),
                    research_papers  = COALESCE(excluded.research_papers,  research_papers),
                    profile_json     = COALESCE(excluded.profile_json,     profile_json),
                    updated_at       = excluded.updated_at
            """, (
                professor_id, user_id, name, department, research_areas,
                paper_titles, ongoing_projects, research_papers,
                self._dumps(profile_json), now,
            ))

    def get_professor(self, professor_id: int) -> Optional[dict]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM professors WHERE professor_id = ?", (professor_id,)
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["profile_json"] = self._loads(d.get("profile_json"))
        return d

    def update_professor_max_students(self, professor_id: int, max_students: int) -> None:
        """Set the supervision capacity limit for a professor."""
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                "UPDATE professors SET max_students = ?, updated_at = ? WHERE professor_id = ?",
                (max(1, int(max_students)), now, professor_id),
            )

    def get_professor_student_count(self, professor_id: int) -> int:
        """Return the number of students currently matched/active under this professor."""
        with self._conn() as conn:
            row = conn.execute(
                """SELECT COUNT(*) FROM students
                   WHERE professor_id = ? AND matching_approved = 1
                   AND supervision_status IN ('matched', 'active')""",
                (professor_id,),
            ).fetchone()
        return row[0] if row else 0

    def is_professor_at_capacity(self, professor_id: int) -> bool:
        """Return True if the professor has reached their max_students limit."""
        prof = self.get_professor(professor_id)
        if not prof:
            return False
        max_s = prof.get("max_students") or 10
        count = self.get_professor_student_count(professor_id)
        return count >= max_s

    # =========================================================================
    # Professor pool
    # =========================================================================

    def get_rejected_professor_ids(self, student_id: int) -> list:
        """Return list of professor_ids that have ever rejected this student."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT professor_id FROM professor_pool WHERE student_id = ? AND status = 'rejected'",
                (student_id,),
            ).fetchall()
        return [r[0] for r in rows]

    # =========================================================================
    # Rejected research ideas
    # =========================================================================

    @staticmethod
    def _idea_hash(idea_text: str) -> str:
        """Stable SHA-256 hash of the normalised research idea string."""
        normalised = " ".join(idea_text.strip().lower().split())
        return hashlib.sha256(normalised.encode("utf-8")).hexdigest()

    def mark_idea_exhausted(
        self,
        student_id:   int,
        idea_text:    str,
        rejected_by:  list[str],   # list of professor names who declined
    ) -> None:
        """Record that a student's research idea has been exhausted — every"""
        idea_hash = self._idea_hash(idea_text)
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO rejected_ideas (student_id, idea_text, idea_hash, rejected_by, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(student_id, idea_hash) DO UPDATE SET
                    rejected_by = excluded.rejected_by
            """, (
                student_id,
                idea_text.strip(),
                idea_hash,
                self._dumps(rejected_by),
                now,
            ))
        logger.info(
            "mark_idea_exhausted | student=%s idea_hash=%s rejected_by=%s",
            student_id, idea_hash[:8], rejected_by,
        )

    def is_idea_exhausted(self, student_id: int, idea_text: str) -> Optional[dict]:
        """Check whether a research idea has already been exhausted for this student."""
        idea_hash = self._idea_hash(idea_text)
        with self._conn() as conn:
            row = conn.execute("""
                SELECT idea_text, rejected_by, created_at
                FROM rejected_ideas
                WHERE student_id = ? AND idea_hash = ?
            """, (student_id, idea_hash)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["rejected_by"] = self._loads(d.get("rejected_by")) or []
        return d

    def get_exhausted_ideas(self, student_id: int) -> list[dict]:
        """Return all exhausted research ideas for a student, newest first."""
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT idea_text, rejected_by, created_at
                FROM rejected_ideas
                WHERE student_id = ?
                ORDER BY idea_id DESC
            """, (student_id,)).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["rejected_by"] = self._loads(d.get("rejected_by")) or []
            result.append(d)
        return result

    def save_professor_pool(self, student_id: int, pool: list) -> None:
        """Save a new ranked professor pool for a student."""
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            # Remove only available entries so rejected history is preserved
            conn.execute(
                "DELETE FROM professor_pool WHERE student_id = ? AND status = 'available'",
                (student_id,),
            )
            for entry in pool:
                conn.execute(
                    """INSERT OR IGNORE INTO professor_pool
                       (student_id, professor_id, rank, similarity_score, status,
                        created_at, updated_at)
                       VALUES (?, ?, ?, ?, 'available', ?, ?)""",
                    (
                        student_id,
                        int(entry["professor_id"]),
                        int(entry["rank"]),
                        float(entry.get("similarity_score") or 0.0),
                        now, now,
                    ),
                )

    def get_professor_pool(self, student_id: int) -> list:
        """Return all pool entries for a student, ordered by rank."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT pp.*, p.name AS professor_name, p.department,
                          p.research_areas, p.max_students
                   FROM professor_pool pp
                   JOIN professors p ON pp.professor_id = p.professor_id
                   WHERE pp.student_id = ?
                   ORDER BY pp.rank ASC""",
                (student_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_pool_entry(self, student_id: int, professor_id: int, status: str) -> None:
        """Update the status of one entry in the student's professor pool."""
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                """UPDATE professor_pool
                   SET status = ?, updated_at = ?
                   WHERE student_id = ? AND professor_id = ?""",
                (status, now, student_id, int(professor_id)),
            )

    def get_next_available_professor(self, student_id: int) -> Optional[dict]:
        """Return the lowest-rank pool entry with status='available' that is not"""
        pool = self.get_professor_pool(student_id)
        for entry in pool:
            if entry["status"] != "available":
                continue
            pid   = entry["professor_id"]
            max_s = entry.get("max_students") or 10
            count = self.get_professor_student_count(pid)
            if count < max_s:
                return entry
        return None

    def get_pool_availability_reason(self, student_id: int) -> str:
        """Explain *why* get_next_available_professor() returned None."""
        pool = self.get_professor_pool(student_id)
        has_available = any(e["status"] == "available" for e in pool)
        if has_available:
            return "at_capacity"
        return "exhausted"

    def clear_professor_pool(self, student_id: int) -> None:
        """Delete only 'available' pool entries; rejected entries are preserved as history."""
        with self._conn() as conn:
            conn.execute(
                "DELETE FROM professor_pool WHERE student_id = ? AND status = 'available'",
                (student_id,),
            )

    # =========================================================================
    # Chat history
    # =========================================================================

    def append_message(
        self,
        student_id: int,
        thread_id:  str,
        role:       str,
        content:    str,
    ) -> None:
        """Append one message to the conversation log."""
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO chat_messages (student_id, thread_id, role, content)
                VALUES (?, ?, ?, ?)
            """, (student_id, thread_id, role, content))

    def get_chat_history(
        self,
        student_id: int,
        thread_id:  Optional[str] = None,
        limit:      int = 200,
    ) -> list[dict]:
        """
        Return messages for a student, newest-last (chronological order).

        If thread_id is given, scope to that thread only.
        """
        with self._conn() as conn:
            if thread_id:
                rows = conn.execute("""
                    SELECT role, content, created_at AS timestamp
                    FROM chat_messages
                    WHERE student_id = ? AND thread_id = ?
                    ORDER BY message_id ASC
                    LIMIT ?
                """, (student_id, thread_id, limit)).fetchall()
            else:
                rows = conn.execute("""
                    SELECT role, content, created_at AS timestamp
                    FROM chat_messages
                    WHERE student_id = ?
                    ORDER BY message_id ASC
                    LIMIT ?
                """, (student_id, limit)).fetchall()
        return [dict(r) for r in rows]

    def save_chat_history_from_state(
        self,
        student_id:   int,
        thread_id:    str,
        chat_history: list[dict],
        since_count:  int = 0,
    ) -> None:
        """Persist new messages from the state's chat_history list."""
        new_messages = chat_history[since_count:]
        for msg in new_messages:
            self.append_message(
                student_id = student_id,
                thread_id  = thread_id,
                role       = msg.get("role", "student"),
                content    = msg.get("content", ""),
            )

    # =========================================================================
    # Requests
    # =========================================================================

    def save_request(
        self,
        request_id:   str,
        student_id:   int,
        *,
        professor_id: Optional[int] = None,
        thread_id:    Optional[str] = None,
        request_type: Optional[str] = None,
        priority:     Optional[str] = None,
        message_text: Optional[str] = None,
        resolved:     bool = False,
        email_status: Optional[str] = None,
    ) -> None:
        """Insert or update a request record."""
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO requests (
                    request_id, student_id, professor_id, thread_id,
                    request_type, priority, message_text,
                    resolved, email_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(request_id) DO UPDATE SET
                    resolved     = excluded.resolved,
                    email_status = excluded.email_status,
                    resolved_at  = CASE WHEN excluded.resolved = 1
                                        THEN strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                                        ELSE resolved_at END
            """, (
                request_id, student_id, professor_id, thread_id,
                request_type, priority, (message_text or "")[:500],
                int(resolved), email_status,
            ))

    def get_open_requests(
        self,
        student_id:   Optional[int] = None,
        professor_id: Optional[int] = None,
    ) -> list[dict]:
        """
        Return all unresolved requests, optionally filtered by student or professor.
        """
        with self._conn() as conn:
            if student_id is not None:
                rows = conn.execute("""
                    SELECT * FROM requests
                    WHERE student_id = ? AND resolved = 0
                    ORDER BY created_at DESC
                """, (student_id,)).fetchall()
            elif professor_id is not None:
                rows = conn.execute("""
                    SELECT r.* FROM requests r
                    JOIN students s ON r.student_id = s.student_id
                    WHERE s.professor_id = ? AND r.resolved = 0
                    ORDER BY r.created_at DESC
                """, (professor_id,)).fetchall()
            else:
                rows = conn.execute("""
                    SELECT * FROM requests WHERE resolved = 0
                    ORDER BY created_at DESC
                """).fetchall()
        return [dict(r) for r in rows]

    def resolve_request(self, request_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute("""
                UPDATE requests SET resolved = 1, resolved_at = ?
                WHERE request_id = ?
            """, (now, request_id))

    # =========================================================================
    # Roadmaps
    # =========================================================================

    def save_roadmap(
        self,
        student_id:      int,
        roadmap_output:  dict,
        professor_id:    Optional[int] = None,
    ) -> None:
        """
        Persist the approved roadmap.  Called after the roadmap module returns
        with human_approved == True.
        """
        approved_at = roadmap_output.get("approved_at")
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO roadmaps (
                    student_id, professor_id, roadmap_json,
                    roadmap_version, judge_score, human_approved, approved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                student_id,
                professor_id,
                self._dumps(roadmap_output),
                roadmap_output.get("roadmap_version", 1),
                roadmap_output.get("judge_score"),
                int(roadmap_output.get("human_approved", False)),
                approved_at,
            ))

    def get_latest_roadmap(self, student_id: int) -> Optional[dict]:
        """Return the most recent roadmap for a student, or None."""
        with self._conn() as conn:
            row = conn.execute("""
                SELECT roadmap_json FROM roadmaps
                WHERE student_id = ? AND human_approved = 1
                ORDER BY roadmap_id DESC LIMIT 1
            """, (student_id,)).fetchone()
        return self._loads(row["roadmap_json"]) if row else None

    # =========================================================================
    # Risk assessments
    # =========================================================================

    def save_risk_assessment(
        self,
        student_id:     int,
        risk_output:    dict,
        professor_id:   Optional[int] = None,
        thread_id:      Optional[str] = None,
    ) -> None:
        """Persist the output of a risk assessment run."""
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO risk_assessments (
                    student_id, professor_id, thread_id,
                    risk_level, raw_risk_score, risk_reason,
                    risk_flags, score_breakdown
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                student_id, professor_id, thread_id,
                risk_output.get("risk_level"),
                risk_output.get("raw_risk_score"),
                risk_output.get("risk_reason"),
                self._dumps(risk_output.get("risk_flags", [])),
                self._dumps(risk_output.get("score_breakdown", {})),
            ))

    def get_latest_risk(self, student_id: int) -> Optional[dict]:
        """Return the most recent risk assessment for a student."""
        with self._conn() as conn:
            row = conn.execute("""
                SELECT * FROM risk_assessments
                WHERE student_id = ?
                ORDER BY assessment_id DESC LIMIT 1
            """, (student_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["risk_flags"]      = self._loads(d.get("risk_flags"))
        d["score_breakdown"] = self._loads(d.get("score_breakdown"))
        return d

    # =========================================================================
    # Audit log
    # =========================================================================

    def save_audit_trace(
        self,
        thread_id:   str,
        audit_trace: list[dict],
        student_id:  Optional[int] = None,
    ) -> None:
        """Persist the full audit_trace list from a completed graph run."""
        with self._conn() as conn:
            conn.executemany("""
                INSERT INTO audit_log (thread_id, student_id, step, detail_json)
                VALUES (?, ?, ?, ?)
            """, [
                (
                    thread_id,
                    student_id,
                    entry.get("step", "unknown"),
                    self._dumps({k: v for k, v in entry.items()
                                 if k not in ("step", "thread_id")}),
                )
                for entry in (audit_trace or [])
            ])

    # =========================================================================
    # Pending approvals (HITL)
    # =========================================================================

    def create_pending_approval(
        self,
        student_id:    int,
        approval_type: str,
        payload:       dict,
        professor_id:  Optional[int] = None,
        thread_id:     Optional[str] = None,
    ) -> int:
        """Create a pending approval record for professor review."""
        # Cancel any existing pending approval of same type for this student
        with self._conn() as conn:
            conn.execute("""
                UPDATE pending_approvals
                SET status = 'rejected', resolved_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                WHERE student_id = ? AND approval_type = ? AND status = 'pending'
            """, (student_id, approval_type))

            cursor = conn.execute("""
                INSERT INTO pending_approvals
                    (student_id, professor_id, thread_id, approval_type, payload_json)
                VALUES (?, ?, ?, ?, ?)
            """, (
                student_id, professor_id, thread_id,
                approval_type, self._dumps(payload),
            ))
            return cursor.lastrowid

    def get_pending_approvals(
        self,
        student_id:    Optional[int] = None,
        professor_id:  Optional[int] = None,
        approval_type: Optional[str] = None,
    ) -> list[dict]:
        """
        Return all pending approval records, optionally filtered.
        """
        conditions = ["pa.status = 'pending'"]
        params: list = []

        if student_id is not None:
            conditions.append("pa.student_id = ?")
            params.append(student_id)
        if professor_id is not None:
            conditions.append(
                "pa.student_id IN (SELECT student_id FROM students WHERE professor_id = ?)"
            )
            params.append(professor_id)
        if approval_type is not None:
            conditions.append("pa.approval_type = ?")
            params.append(approval_type)

        where = " AND ".join(conditions)
        with self._conn() as conn:
            rows = conn.execute(f"""
                SELECT pa.*, s.name AS student_name
                FROM pending_approvals pa
                LEFT JOIN students s ON pa.student_id = s.student_id
                WHERE {where}
                ORDER BY pa.created_at DESC
            """, params).fetchall()

        result = []
        for r in rows:
            d = dict(r)
            d["payload_json"] = self._loads(d.get("payload_json"))
            d["response_json"] = self._loads(d.get("response_json"))
            result.append(d)
        return result

    def resolve_pending_approval(
        self,
        approval_id: int,
        approved:    bool,
        response:    Optional[dict] = None,
    ) -> Optional[dict]:
        """
        Approve or reject a pending approval.
        Returns the resolved record, or None if not found.
        """
        now = datetime.now(timezone.utc).isoformat()
        status = "approved" if approved else "rejected"
        with self._conn() as conn:
            conn.execute("""
                UPDATE pending_approvals
                SET status = ?, response_json = ?, resolved_at = ?
                WHERE approval_id = ? AND status = 'pending'
            """, (status, self._dumps(response or {}), now, approval_id))

            row = conn.execute(
                "SELECT * FROM pending_approvals WHERE approval_id = ?",
                (approval_id,)
            ).fetchone()

        if row is None:
            return None
        d = dict(row)
        d["payload_json"] = self._loads(d.get("payload_json"))
        d["response_json"] = self._loads(d.get("response_json"))
        return d

    def get_approval_for_student(
        self,
        student_id:    int,
        approval_type: str,
    ) -> Optional[dict]:
        """
        Return the most recent approval record for a student+type, regardless
        of status.  Used to check if an approval exists before re-running a
        workflow.
        """
        with self._conn() as conn:
            row = conn.execute("""
                SELECT * FROM pending_approvals
                WHERE student_id = ? AND approval_type = ?
                ORDER BY approval_id DESC LIMIT 1
            """, (student_id, approval_type)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["payload_json"] = self._loads(d.get("payload_json"))
        d["response_json"] = self._loads(d.get("response_json"))
        return d

    # =========================================================================
    # Convenience loader — called by main_graph before graph.invoke()
    # =========================================================================

    def load_state_for_student(self, student_id: int, thread_id: str) -> dict:
        """Load everything needed to populate the unified state before a student turn."""
        student = self.get_student(student_id) or {}
        profile = student.get("profile_json") or {}

        # Build student_profile from both profile_json and flat columns
        student_profile = {
            "name":               student.get("name"),
            "degree":             student.get("degree"),
            "year":               student.get("year"),
            "gpa":                student.get("gpa"),
            "tools_known":        student.get("tools_known") or [],
            "research_interest":  student.get("research_interest"),
            **profile,           # profile_json fields override if present
        }

        return {
            "supervision_status":    student.get("supervision_status", "unmatched"),
            "matching_approved":     student.get("matching_approved", False),
            "professor_id":          student.get("professor_id"),
            "student_profile":       student_profile,
            "preferred_departments": student.get("preferred_departments") or [],
            "attendance_rate":       student.get("attendance_rate"),
            "days_until_deadline":   student.get("days_until_deadline"),
            "days_delayed":          student.get("days_delayed"),
            "pending_count":         student.get("pending_count"),
            "interactions_per_week": student.get("interactions_per_week"),
            "chat_history":         self.get_chat_history(student_id, thread_id),
        }

    def load_state_for_professor(
        self,
        professor_id: int,
        student_id:   int,
        thread_id:    str,
    ) -> dict:
        """
        Load everything needed for the professor dashboard turn.

        Returns fields ready to merge into the unified state.
        """
        student = self.get_student(student_id) or {}

        return {
            "student_id":           student_id,
            "professor_id":         professor_id,
            "supervision_status":   student.get("supervision_status", "unmatched"),
            "attendance_rate":      student.get("attendance_rate"),
            "days_until_deadline":  student.get("days_until_deadline"),
            "days_delayed":         student.get("days_delayed"),
            "pending_count":        student.get("pending_count"),
            "interactions_per_week": student.get("interactions_per_week"),
            "chat_history":         self.get_chat_history(student_id),  # all threads
        }

    # =========================================================================
    # Convenience saver — called by main_graph after graph.invoke() returns
    # =========================================================================

    def save_state_after_run(
        self,
        result:     dict,
        student_id: int,
        thread_id:  str,
        role:       str,
        pre_chat_count: int = 0,
        pre_run_status:   Optional[str]  = None,
        pre_run_approved: Optional[bool] = None,
        is_resume: bool = False,
    ) -> None:
        """Persist all state changes produced by a completed graph run."""
        professor_id = result.get("professor_id")

        # ── 1. Update supervision lifecycle ───────────────────────────────────
        #    Only write if a module ACTUALLY changed the status during the run.
        #    Comparing result vs pre-run prevents clobbering with stale defaults.
        new_status   = result.get("supervision_status")
        new_approved = result.get("matching_approved")

        status_changed   = (new_status is not None
                            and new_status != pre_run_status)
        approved_changed = (new_approved is not None
                            and new_approved != pre_run_approved)

        if status_changed or approved_changed:
            self.update_supervision_status(
                student_id         = student_id,
                supervision_status = new_status or pre_run_status or "unmatched",
                matching_approved  = new_approved if approved_changed else None,
                professor_id       = professor_id,
            )

        # ── 2. Persist new chat messages ──────────────────────────────────────
        # On resume, chat_history already reflects what's in the DB (the graph
        # doesn't receive fresh messages between interrupt and resume), so
        # re-running this would duplicate everything. Skip.
        if not is_resume:
            chat_history = result.get("chat_history") or []
            self.save_chat_history_from_state(
                student_id   = student_id,
                thread_id    = thread_id,
                chat_history = chat_history,
                since_count  = pre_chat_count,
            )

        # ── 3. Persist new user message (query) as student turn ───────────────
        #    The graph itself doesn't append the user's own message to chat_history,
        #    so we store it here from the input fields.
        #    On resume, `query` is the STALE query from the original run — skip it
        #    to avoid replaying the old message (same for final_answer).
        query = result.get("query") or result.get("message_text") or ""
        if query and role == "student" and not is_resume:
            self.append_message(
                student_id = student_id,
                thread_id  = thread_id,
                role       = "student",
                content    = query,
            )
        # Store assistant reply — ONLY for student sessions.
        # Professor graph runs produce dashboard summaries (risk, chat summary)
        # which are NOT chat messages and must not pollute the triadic thread.
        final_answer = result.get("final_answer") or ""
        if final_answer and role == "student" and not is_resume:
            self.append_message(
                student_id = student_id,
                thread_id  = thread_id,
                role       = "assistant",
                content    = final_answer,
            )

        module_outputs = result.get("module_outputs") or {}

        # ── 4. Persist request if created ────────────────────────────────────
        # Skip on resume: the request was already persisted during the original
        # run, and the module_outputs we see on resume still carry the same
        # request_id, which would cause duplicates/replays.
        req_out = module_outputs.get("request_analysis") or {}
        if (not is_resume) and req_out.get("professor_request_created") and req_out.get("request_id"):
            self.save_request(
                request_id   = req_out["request_id"],
                student_id   = student_id,
                professor_id = professor_id,
                thread_id    = thread_id,
                request_type = req_out.get("request_type"),
                priority     = req_out.get("priority"),
                message_text = result.get("message_text") or result.get("query"),
                resolved     = bool(req_out.get("resolved")),
                email_status = req_out.get("email_status"),
            )

        # ── 5. Persist roadmap if approved ────────────────────────────────────
        roadmap_out = module_outputs.get("roadmap") or {}
        if roadmap_out.get("human_approved"):
            self.save_roadmap(
                student_id     = student_id,
                roadmap_output = roadmap_out,
                professor_id   = professor_id,
            )

        # ── 6. Persist risk assessment ────────────────────────────────────────
        risk_out = module_outputs.get("risk_assessment") or {}
        if risk_out.get("risk_level"):
            self.save_risk_assessment(
                student_id   = student_id,
                risk_output  = risk_out,
                professor_id = professor_id,
                thread_id    = thread_id,
            )
            # Keep the flat signal columns on the student row fresh
            self.update_risk_signals(
                student_id            = student_id,
                attendance_rate       = result.get("attendance_rate"),
                days_until_deadline   = result.get("days_until_deadline"),
                days_delayed          = result.get("days_delayed"),
                pending_count         = result.get("pending_count"),
                interactions_per_week = result.get("interactions_per_week"),
            )

        # ── 7. Persist audit trace ────────────────────────────────────────────
        self.save_audit_trace(
            thread_id   = thread_id,
            audit_trace = result.get("audit_trace") or [],
            student_id  = student_id,
        )

        logger.info(
            "save_state_after_run | student=%s thread=%s role=%s status=%s (changed=%s)",
            student_id, thread_id, role, new_status,
            status_changed or approved_changed,
        )

    # ------------------------------------------------------------------
    # Professor report inbox + scoring (consumed by risk_assessment)
    # ------------------------------------------------------------------

    def enqueue_professor_report(
        self,
        *,
        report_id: str,
        student_id: int,
        professor_id: int,
        report_title: str,
        category: str,
        final_summary: str,
        summary_json: str = "",
    ) -> None:
        """Deliver an approved report summary to the professor's inbox."""
        import json as _json
        with self._conn() as c:
            c.execute(
                """
                INSERT OR REPLACE INTO professor_report_inbox
                  (report_id, student_id, professor_id, report_title,
                   category, final_summary, summary_json, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')
                """,
                (report_id, int(student_id), int(professor_id),
                 report_title, category, final_summary,
                 summary_json if isinstance(summary_json, str)
                 else _json.dumps(summary_json)),
            )

    def get_professor_inbox(self, professor_id: int, status: str = "pending") -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM professor_report_inbox "
                "WHERE professor_id=? AND status=? ORDER BY created_at DESC",
                (int(professor_id), status),
            ).fetchall()
        return [dict(r) for r in rows]

    def score_professor_report(
        self,
        *,
        inbox_id: int,
        report_id: str,
        student_id: int,
        professor_id: int,
        score: int,
        remarks: str = "",
    ) -> None:
        """Professor submits score+remarks; marks inbox item scored."""
        score = max(1, min(10, int(score)))
        with self._conn() as c:
            c.execute(
                "INSERT INTO report_scores "
                "  (report_id, student_id, professor_id, score, remarks) "
                "VALUES (?, ?, ?, ?, ?)",
                (report_id, int(student_id), int(professor_id), score, remarks),
            )
            c.execute(
                "UPDATE professor_report_inbox SET status='scored' WHERE inbox_id=?",
                (int(inbox_id),),
            )

    def mean_professor_score(self, student_id: int) -> float | None:
        """Mean of all professor scores for a student, or None if none exist.
        Used by risk_assessment as a feature."""
        with self._conn() as c:
            row = c.execute(
                "SELECT AVG(score) AS avg FROM report_scores WHERE student_id=?",
                (int(student_id),),
            ).fetchone()
        if not row or row["avg"] is None:
            return None
        return float(row["avg"])

    # ------------------------------------------------------------------
    # Side-channel change log for report HITL rejections.
    # Written from the approval panel directly (not from inside the graph),
    # so it's immune to LangGraph state-replay quirks.
    # ------------------------------------------------------------------

    def _ensure_report_change_log_table(self) -> None:
        with self._conn() as c:
            c.execute("""
                CREATE TABLE IF NOT EXISTS report_change_log (
                    log_id     INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id  TEXT    NOT NULL,
                    student_id INTEGER NOT NULL,
                    kind       TEXT    NOT NULL,  -- 'category' | 'summary'
                    detail     TEXT,              -- JSON or plain note
                    created_at TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
                )
            """)

    def log_report_change(
        self,
        *,
        thread_id: str,
        student_id: int,
        kind: str,           # 'category' or 'summary'
        detail: str,
    ) -> None:
        self._ensure_report_change_log_table()
        with self._conn() as c:
            c.execute(
                "INSERT INTO report_change_log (thread_id, student_id, kind, detail) "
                "VALUES (?, ?, ?, ?)",
                (thread_id, int(student_id), kind, detail),
            )

    def get_report_change_log(self, thread_id: str) -> list[dict]:
        self._ensure_report_change_log_table()
        with self._conn() as c:
            rows = c.execute(
                "SELECT kind, detail, created_at FROM report_change_log "
                "WHERE thread_id=? ORDER BY log_id ASC",
                (thread_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def clear_report_change_log(self, thread_id: str) -> None:
        self._ensure_report_change_log_table()
        with self._conn() as c:
            c.execute("DELETE FROM report_change_log WHERE thread_id=?", (thread_id,))
