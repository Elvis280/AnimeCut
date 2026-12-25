"""SQLite metadata store for episodes, scenes, generated reels, and job logs."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DB_PATH, ensure_directories


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    ensure_directories()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    with connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                file_hash       TEXT UNIQUE NOT NULL,
                anime_name      TEXT NOT NULL,
                episode_title   TEXT NOT NULL,
                source_path     TEXT NOT NULL,
                archived_path   TEXT,
                file_size       INTEGER NOT NULL,
                duration_sec    REAL NOT NULL,
                width           INTEGER NOT NULL,
                height          INTEGER NOT NULL,
                fps             REAL NOT NULL,
                has_audio       INTEGER NOT NULL DEFAULT 1,
                status          TEXT NOT NULL DEFAULT 'registered',
                error_message   TEXT,
                created_at      TEXT NOT NULL,
                analyzed_at     TEXT,
                archived_at     TEXT
            );

            CREATE TABLE IF NOT EXISTS scenes (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id      INTEGER NOT NULL,
                scene_index     INTEGER NOT NULL,
                start_sec       REAL NOT NULL,
                end_sec         REAL NOT NULL,
                duration_sec    REAL NOT NULL,
                audio_rms       REAL DEFAULT 0.0,
                brightness      REAL DEFAULT 0.0,
                motion_score    REAL DEFAULT 0.0,
                cut_score       REAL DEFAULT 0.0,
                tag             TEXT DEFAULT 'normal',
                keyframe_path   TEXT,
                transcript      TEXT,
                description     TEXT,
                description_source TEXT DEFAULT 'heuristic',
                embedding_json  TEXT,
                FOREIGN KEY (episode_id) REFERENCES episodes(id) ON DELETE CASCADE,
                UNIQUE (episode_id, scene_index)
            );

            CREATE TABLE IF NOT EXISTS reels (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                scope           TEXT NOT NULL,
                anime_name      TEXT NOT NULL,
                episode_id      INTEGER,
                category        TEXT NOT NULL,
                output_path     TEXT NOT NULL,
                duration_sec    REAL,
                size_bytes      INTEGER,
                plan_json       TEXT,
                verified        INTEGER NOT NULL DEFAULT 0,
                created_at      TEXT NOT NULL,
                FOREIGN KEY (episode_id) REFERENCES episodes(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS jobs (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id      INTEGER,
                stage           TEXT NOT NULL,
                status          TEXT NOT NULL,
                message         TEXT,
                created_at      TEXT NOT NULL,
                FOREIGN KEY (episode_id) REFERENCES episodes(id) ON DELETE SET NULL
            );
            """
        )
        # Idempotent migrations for existing DBs
        cols = {r[1] for r in conn.execute("PRAGMA table_info(scenes)").fetchall()}
        if "motion_score" not in cols:
            conn.execute("ALTER TABLE scenes ADD COLUMN motion_score REAL DEFAULT 0.0")
        if "description_source" not in cols:
            conn.execute("ALTER TABLE scenes ADD COLUMN description_source TEXT DEFAULT 'heuristic'")


def resolve_episode_source(ep: dict[str, Any]) -> str:
    """Resolve an episode's playable video path safely: source_path first, then archived_path."""
    for key in ("source_path", "archived_path"):
        val = ep.get(key)
        if val and Path(val).exists():
            return str(val)
    raise FileNotFoundError(
        f"Episode #{ep.get('id')} video missing (checked source_path={ep.get('source_path')!r}, "
        f"archived_path={ep.get('archived_path')!r})"
    )


def log_job(stage: str, status: str, message: str = "", episode_id: int | None = None) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO jobs (episode_id, stage, status, message, created_at) VALUES (?, ?, ?, ?, ?)",
            (episode_id, stage, status, message, _now()),
        )


def get_episode_by_hash(file_hash: str) -> dict[str, Any] | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM episodes WHERE file_hash = ?", (file_hash,)).fetchone()
        return dict(row) if row else None


def list_episodes(status: str | None = None) -> list[dict[str, Any]]:
    with connect() as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM episodes WHERE status = ? ORDER BY id DESC", (status,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM episodes ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]


def register_episode(record: dict[str, Any]) -> int:
    with connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO episodes (
                file_hash, anime_name, episode_title, source_path,
                file_size, duration_sec, width, height, fps, has_audio,
                status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'registered', ?)
            """,
            (
                record["file_hash"],
                record["anime_name"],
                record["episode_title"],
                record["source_path"],
                record["file_size"],
                record["duration_sec"],
                record["width"],
                record["height"],
                record["fps"],
                int(record["has_audio"]),
                _now(),
            ),
        )
        return int(cur.lastrowid)


def update_episode_status(
    episode_id: int,
    status: str,
    error_message: str | None = None,
    analyzed: bool = False,
    archived_path: str | None = None,
) -> None:
    fields = ["status = ?", "error_message = ?"]
    params: list[Any] = [status, error_message]
    if analyzed:
        fields.append("analyzed_at = ?")
        params.append(_now())
    if archived_path:
        fields.append("archived_path = ?")
        params.append(archived_path)
        fields.append("archived_at = ?")
        params.append(_now())
    params.append(episode_id)
    with connect() as conn:
        conn.execute(f"UPDATE episodes SET {', '.join(fields)} WHERE id = ?", params)


def replace_scenes(episode_id: int, scenes: list[dict[str, Any]]) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM scenes WHERE episode_id = ?", (episode_id,))
        conn.executemany(
            """
            INSERT INTO scenes (
                episode_id, scene_index, start_sec, end_sec, duration_sec,
                audio_rms, brightness, motion_score, cut_score, tag,
                keyframe_path, transcript, description, description_source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    episode_id,
                    s["scene_index"],
                    s["start_sec"],
                    s["end_sec"],
                    s["duration_sec"],
                    s.get("audio_rms", 0.0),
                    s.get("brightness", 0.0),
                    s.get("motion_score", 0.0),
                    s.get("cut_score", 0.0),
                    s.get("tag", "normal"),
                    s.get("keyframe_path"),
                    s.get("transcript"),
                    s.get("description"),
                    s.get("description_source", "heuristic"),
                )
                for s in scenes
            ],
        )


def get_scenes(episode_id: int, tag: str | None = None) -> list[dict[str, Any]]:
    with connect() as conn:
        if tag:
            rows = conn.execute(
                "SELECT * FROM scenes WHERE episode_id = ? AND tag = ? ORDER BY scene_index",
                (episode_id, tag),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM scenes WHERE episode_id = ? ORDER BY scene_index",
                (episode_id,),
            ).fetchall()
        return [dict(r) for r in rows]


def record_reel(
    scope: str,
    anime_name: str,
    category: str,
    output_path: str,
    duration_sec: float | None,
    size_bytes: int | None,
    plan_json: str | None,
    verified: bool,
    episode_id: int | None = None,
) -> int:
    with connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO reels (
                scope, anime_name, episode_id, category, output_path,
                duration_sec, size_bytes, plan_json, verified, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scope, anime_name, episode_id, category, output_path,
                duration_sec, size_bytes, plan_json, int(verified), _now(),
            ),
        )
        return int(cur.lastrowid)


def summary_stats() -> dict[str, int]:
    with connect() as conn:
        ep_total = conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        ep_analyzed = conn.execute("SELECT COUNT(*) FROM episodes WHERE status IN ('analyzed','archived')").fetchone()[0]
        ep_archived = conn.execute("SELECT COUNT(*) FROM episodes WHERE status = 'archived'").fetchone()[0]
        scenes_total = conn.execute("SELECT COUNT(*) FROM scenes").fetchone()[0]
        reels_total = conn.execute("SELECT COUNT(*) FROM reels").fetchone()[0]
        return {
            "episodes_total": ep_total,
            "episodes_analyzed": ep_analyzed,
            "episodes_archived": ep_archived,
            "scenes_total": scenes_total,
            "reels_total": reels_total,
        }


def reset_stale_jobs(include_errors: bool = True) -> int:
    """Resumable recovery: reset episodes stuck in 'analyzing' (or 'error') back to 'registered'."""
    statuses = ("analyzing", "error") if include_errors else ("analyzing",)
    placeholders = ",".join("?" for _ in statuses)
    with connect() as conn:
        cur = conn.execute(
            f"UPDATE episodes SET status = 'registered', error_message = NULL WHERE status IN ({placeholders})",
            statuses,
        )
        return cur.rowcount
