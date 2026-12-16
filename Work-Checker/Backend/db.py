import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "work_checker.db"


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS check_sessions (
                id TEXT PRIMARY KEY,
                image_filename TEXT NOT NULL,
                has_error INTEGER NOT NULL,
                error_bbox TEXT,
                subject TEXT,
                topic TEXT,
                error_tag TEXT,
                error_display_name TEXT,
                error_line_transcription TEXT,
                hidden_explanation TEXT,
                verification_log TEXT,
                practice_json TEXT,
                counts_for_mastery INTEGER DEFAULT 1,
                q1_attempts INTEGER DEFAULT 0,
                q2_attempts INTEGER DEFAULT 0,
                q1_solved INTEGER DEFAULT 0,
                q2_solved INTEGER DEFAULT 0,
                unlocked INTEGER DEFAULT 0,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                resolved_at DATETIME
            );

            CREATE TABLE IF NOT EXISTS skill_mastery (
                error_tag TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                subject TEXT,
                topic TEXT,
                times_encountered INTEGER DEFAULT 1,
                times_resolved INTEGER DEFAULT 0,
                first_try_fixes INTEGER DEFAULT 0,
                mastery_score REAL DEFAULT 0.0,
                last_seen_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                last_resolved_at DATETIME
            );

            CREATE TABLE IF NOT EXISTS drill_sessions (
                id TEXT PRIMARY KEY,
                error_tag TEXT NOT NULL,
                display_name TEXT NOT NULL,
                subject TEXT,
                topic TEXT,
                practice_json TEXT NOT NULL,
                q1_attempts INTEGER DEFAULT 0,
                q2_attempts INTEGER DEFAULT 0,
                q1_solved INTEGER DEFAULT 0,
                q2_solved INTEGER DEFAULT 0,
                completed INTEGER DEFAULT 0,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            """
        )

        # Safe migrations for existing databases
        cols = {r[1] for r in conn.execute("PRAGMA table_info(check_sessions)").fetchall()}
        if "error_line_transcription" not in cols:
            conn.execute("ALTER TABLE check_sessions ADD COLUMN error_line_transcription TEXT")
        if "counts_for_mastery" not in cols:
            conn.execute("ALTER TABLE check_sessions ADD COLUMN counts_for_mastery INTEGER DEFAULT 1")
        if "verification_log" not in cols:
            conn.execute("ALTER TABLE check_sessions ADD COLUMN verification_log TEXT")
        conn.commit()