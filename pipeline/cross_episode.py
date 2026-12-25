"""Phase 3: Cross-Episode scene embedding & semantic discovery using Ollama nomic-embed-text."""

import json
from typing import Any

import httpx
import numpy as np

from . import db
from .config import get_logger

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text:latest"
logger = get_logger("cross_episode")


def _embed_batch(texts: list[str], model: str = EMBED_MODEL) -> list[list[float]]:
    r = httpx.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": model, "input": texts},
        timeout=180.0,
    )
    r.raise_for_status()
    return r.json()["embeddings"]


def _embed_text(text: str, model: str = EMBED_MODEL) -> list[float]:
    return _embed_batch([text], model=model)[0]


def embed_episode_scenes(episode_id: int | None = None, model: str = EMBED_MODEL, batch_size: int = 32) -> dict[str, int]:
    """Compute and store embeddings for unembedded scenes in SQLite using batched /api/embed."""
    db.init_db()
    with db.connect() as conn:
        if episode_id is not None:
            rows = conn.execute(
                "SELECT id, tag, duration_sec, audio_rms, brightness, cut_score, transcript, description "
                "FROM scenes WHERE episode_id = ? AND embedding_json IS NULL",
                (episode_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, tag, duration_sec, audio_rms, brightness, cut_score, transcript, description "
                "FROM scenes WHERE embedding_json IS NULL"
            ).fetchall()

    texts = []
    ids = []
    for row in rows:
        parts = [
            f"tag: {row['tag']}",
            f"duration: {row['duration_sec']:.1f}s",
            f"energy: {'very high' if row['audio_rms'] > 0.14 else 'high' if row['audio_rms'] > 0.09 else 'medium' if row['audio_rms'] > 0.04 else 'calm quiet'}",
            f"lighting: {'dark dramatic' if row['brightness'] < 65 else 'bright vivid' if row['brightness'] > 140 else 'balanced'}",
            f"pacing: {'fast cut' if row['cut_score'] > 0.55 else 'normal cut'}",
        ]
        if row["transcript"]:
            parts.append(f"dialogue: {row['transcript']}")
        if row["description"]:
            parts.append(row["description"])
        texts.append(" | ".join(parts))
        ids.append(row["id"])

    updated = 0
    for i in range(0, len(texts), batch_size):
        vecs = _embed_batch(texts[i:i + batch_size], model=model)
        with db.connect() as conn:
            conn.executemany(
                "UPDATE scenes SET embedding_json = ? WHERE id = ?",
                [(json.dumps(v), sid) for sid, v in zip(ids[i:i + batch_size], vecs)],
            )
        updated += len(vecs)

    logger.info("Embedded %d scenes using %s", updated, model)
    return {"embedded": updated}


def search_scenes(query: str, anime_name: str | None = None, top_k: int = 10, model: str = EMBED_MODEL) -> list[dict[str, Any]]:
    """Semantic cosine-similarity search across all analyzed episodes in SQLite."""
    q_vec = np.array(_embed_text(query, model=model), dtype=np.float32)
    q_norm = np.linalg.norm(q_vec) + 1e-8

    sql = """
        SELECT s.id, s.episode_id, e.anime_name, e.episode_title, e.source_path,
               s.scene_index, s.start_sec, s.end_sec, s.duration_sec,
               s.audio_rms, s.brightness, s.tag, s.keyframe_path, s.description, s.embedding_json
        FROM scenes s
        JOIN episodes e ON e.id = s.episode_id
        WHERE s.embedding_json IS NOT NULL
    """
    params: list[Any] = []
    if anime_name:
        sql += " AND e.anime_name = ?"
        params.append(anime_name)

    with db.connect() as conn:
        rows = conn.execute(sql, params).fetchall()

    scored: list[dict[str, Any]] = []
    for r in rows:
        v = np.array(json.loads(r["embedding_json"]), dtype=np.float32)
        score = float(np.dot(q_vec, v) / (q_norm * (np.linalg.norm(v) + 1e-8)))
        item = dict(r)
        item.pop("embedding_json", None)
        item["similarity"] = round(score, 4)
        scored.append(item)

    scored.sort(key=lambda x: x["similarity"], reverse=True)
    return scored[:top_k]


def build_cross_episode_manifest(query: str, anime_name: str | None = None, n_clips: int = 10, beat_sec: float = 0.55) -> dict[str, Any]:
    """Return a cross-episode montage manifest combining top matching scenes across episodes."""
    hits = search_scenes(query, anime_name=anime_name, top_k=max(n_clips * 2, 16))
    selected = []
    for h in hits:
        if all(not (c["episode_id"] == h["episode_id"] and abs(c["start_sec"] - h["start_sec"]) < 2.0) for c in selected):
            selected.append({
                "episode_id": h["episode_id"],
                "anime_name": h["anime_name"],
                "source_path": h["source_path"],
                "start_sec": h["start_sec"],
                "tag": h["tag"],
                "similarity": h["similarity"],
                "bw": (len(selected) % 3 == 2),
            })
        if len(selected) >= n_clips:
            break
    return {
        "scope": "cross_episode",
        "query": query,
        "beat_sec": beat_sec,
        "clips": selected,
    }
