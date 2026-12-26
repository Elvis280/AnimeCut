"""SQLite persistent store for projects, checkpoints, character bible, shots, and assets."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ProjectDB:
    """Per-project SQLite database stored inside projects/<project_id>/project.db."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key         TEXT PRIMARY KEY,
                    value_json  TEXT NOT NULL,
                    updated_at  TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS stages (
                    stage       TEXT PRIMARY KEY,
                    status      TEXT NOT NULL,
                    message     TEXT,
                    updated_at  TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS characters (
                    char_id         TEXT PRIMARY KEY,
                    name            TEXT NOT NULL,
                    identity_json   TEXT NOT NULL,
                    approved        INTEGER NOT NULL DEFAULT 0,
                    updated_at      TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS scenes (
                    scene_id    TEXT PRIMARY KEY,
                    order_index INTEGER NOT NULL,
                    data_json   TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS shots (
                    shot_id             TEXT PRIMARY KEY,
                    scene_id            TEXT NOT NULL,
                    order_index         INTEGER NOT NULL,
                    style_id            TEXT NOT NULL,
                    image_path          TEXT,
                    audio_path          TEXT,
                    clip_path           TEXT,
                    consistency_score   REAL,
                    approved            INTEGER NOT NULL DEFAULT 0,
                    data_json           TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS continuity_log (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    char_id     TEXT NOT NULL,
                    shot_id     TEXT NOT NULL,
                    score       REAL NOT NULL,
                    status      TEXT NOT NULL,
                    notes       TEXT,
                    created_at  TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS logs (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    level       TEXT NOT NULL,
                    stage       TEXT NOT NULL,
                    message     TEXT NOT NULL,
                    created_at  TEXT NOT NULL
                );
                """
            )

    def set_meta(self, key: str, value: Any) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO metadata (key, value_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at",
                (key, json.dumps(value), _now()),
            )

    def get_meta(self, key: str, default: Any = None) -> Any:
        with self.connect() as conn:
            row = conn.execute("SELECT value_json FROM metadata WHERE key = ?", (key,)).fetchone()
            return json.loads(row["value_json"]) if row else default

    def set_stage(self, stage: str, status: str, message: str = "") -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO stages (stage, status, message, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(stage) DO UPDATE SET status=excluded.status, message=excluded.message, updated_at=excluded.updated_at",
                (stage, status, message, _now()),
            )
            conn.execute(
                "INSERT INTO logs (level, stage, message, created_at) VALUES (?, ?, ?, ?)",
                ("ERROR" if status == "failed" else "INFO", stage, f"[{status}] {message}", _now()),
            )

    def get_stages(self) -> dict[str, dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT stage, status, message, updated_at FROM stages").fetchall()
            return {r["stage"]: dict(r) for r in rows}

    def save_characters(self, chars: list[dict[str, Any]]) -> None:
        with self.connect() as conn:
            for c in chars:
                conn.execute(
                    "INSERT INTO characters (char_id, name, identity_json, approved, updated_at) VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(char_id) DO UPDATE SET name=excluded.name, identity_json=excluded.identity_json, approved=excluded.approved, updated_at=excluded.updated_at",
                    (c["char_id"], c["name"], json.dumps(c), int(c.get("approved", 0)), _now()),
                )

    def get_characters(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT identity_json, approved FROM characters ORDER BY char_id").fetchall()
            out = []
            for r in rows:
                d = json.loads(r["identity_json"])
                d["approved"] = bool(r["approved"])
                out.append(d)
            return out

    def save_scenes(self, scenes: list[dict[str, Any]]) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM scenes")
            conn.executemany(
                "INSERT INTO scenes (scene_id, order_index, data_json) VALUES (?, ?, ?)",
                [(s["scene_id"], s["order_index"], json.dumps(s)) for s in scenes],
            )

    def get_scenes(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT data_json FROM scenes ORDER BY order_index").fetchall()
            return [json.loads(r["data_json"]) for r in rows]

    def save_shots(self, shots: list[dict[str, Any]]) -> None:
        with self.connect() as conn:
            for s in shots:
                conn.execute(
                    """
                    INSERT INTO shots (
                        shot_id, scene_id, order_index, style_id,
                        image_path, audio_path, clip_path, consistency_score, approved, data_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(shot_id) DO UPDATE SET
                        scene_id=excluded.scene_id,
                        order_index=excluded.order_index,
                        style_id=excluded.style_id,
                        image_path=COALESCE(excluded.image_path, shots.image_path),
                        audio_path=COALESCE(excluded.audio_path, shots.audio_path),
                        clip_path=COALESCE(excluded.clip_path, shots.clip_path),
                        consistency_score=COALESCE(excluded.consistency_score, shots.consistency_score),
                        approved=excluded.approved,
                        data_json=excluded.data_json
                    """,
                    (
                        s["shot_id"], s["scene_id"], s["order_index"], s["style_id"],
                        s.get("image_path"), s.get("audio_path"), s.get("clip_path"),
                        s.get("consistency_score"), int(bool(s.get("approved", False))), json.dumps(s),
                    ),
                )

    def get_shots(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT image_path, audio_path, clip_path, consistency_score, approved, data_json "
                "FROM shots ORDER BY order_index"
            ).fetchall()
            out = []
            for r in rows:
                d = json.loads(r["data_json"])
                d["image_path"] = r["image_path"] or d.get("image_path")
                d["audio_path"] = r["audio_path"] or d.get("audio_path")
                d["clip_path"] = r["clip_path"] or d.get("clip_path")
                d["consistency_score"] = r["consistency_score"]
                d["approved"] = bool(r["approved"])
                out.append(d)
            return out

    def log_continuity(self, char_id: str, shot_id: str, score: float, status: str, notes: str = "") -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO continuity_log (char_id, shot_id, score, status, notes, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (char_id, shot_id, score, status, notes, _now()),
            )
