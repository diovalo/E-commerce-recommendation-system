"""Shared server-side budgets. Fail closed if storage cannot be updated."""

import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path


def research():
    return (
        os.getenv("SHOPSENSE_MODE") == "research"
        and os.getenv("SHOPSENSE_ALLOW_LABELS") == "1"
    )


class QuotaExceeded(RuntimeError):
    pass


def charge(kind, now=None):
    if os.getenv("SHOPSENSE_MODE") == "research":
        return
    now = time.time() if now is None else now
    path = Path(os.getenv("SHOPSENSE_QUOTA_DB", ".local/budget.sqlite3"))
    try:
        minute = int(
            os.getenv("SHOPSENSE_" + kind + "_RPM", "12" if kind == "GROQ" else "60")
        )
        daily = int(
            os.getenv(
                "SHOPSENSE_" + kind + "_DAILY", "200" if kind == "GROQ" else "2500"
            )
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=3)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS calls (kind TEXT, at REAL)")
            db.execute("DELETE FROM calls WHERE at<=?", (now - 86400,))
            total, recent = db.execute(
                "SELECT COUNT(*),COUNT(CASE WHEN at>? THEN 1 END) FROM calls WHERE kind=?",
                (now - 60, kind),
            ).fetchone()
            if total >= daily or recent >= minute:
                raise QuotaExceeded("Server rate limit or daily quota reached.")
            db.execute("INSERT INTO calls VALUES (?,?)", (kind, now))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise QuotaExceeded("Inference quota unavailable.") from exc
