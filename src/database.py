"""
database.py
------------
Lightweight SQLite logging for the agent's prediction history.

We deliberately store only metadata about each prediction (filename,
model used, predicted class, confidence, duration) -- not the raw audio
itself -- to keep the log small and avoid storing personal voice
recordings longer than necessary.
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "agent_logs.db")


def _get_connection():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db():
    conn = _get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS prediction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            filename TEXT NOT NULL,
            model_name TEXT NOT NULL,
            predicted_class TEXT NOT NULL,
            confidence REAL,
            audio_duration REAL
        )
    """)
    conn.commit()
    conn.close()


def log_prediction(filename: str, model_name: str, predicted_class: str,
                    confidence: float | None, audio_duration: float):
    init_db()
    conn = _get_connection()
    conn.execute(
        """INSERT INTO prediction_logs
           (timestamp, filename, model_name, predicted_class, confidence, audio_duration)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (datetime.now().isoformat(timespec="seconds"), filename, model_name,
         predicted_class, confidence, audio_duration),
    )
    conn.commit()
    conn.close()


def get_all_logs():
    init_db()
    conn = _get_connection()
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM prediction_logs ORDER BY timestamp DESC"
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def clear_logs():
    init_db()
    conn = _get_connection()
    conn.execute("DELETE FROM prediction_logs")
    conn.commit()
    conn.close()
