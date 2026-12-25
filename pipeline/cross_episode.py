"""Phase 3: Cross-Episode semantic discovery, clip validation, and multi-source rendering."""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from . import archive, db
from .config import get_logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import reel_engine as eng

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


def embedding_quality_summary(episode_id: int | None = None) -> dict[str, int]:
    """Report how many scenes have real transcripts or vision descriptions via explicit DB metadata."""
    with db.connect() as conn:
        if episode_id is not None:
            rows = conn.execute(
                "SELECT transcript, description_source FROM scenes WHERE episode_id = ?", (episode_id,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT transcript, description_source FROM scenes").fetchall()
    total = len(rows)
    with_transcript = sum(1 for r in rows if r["transcript"])
    with_vision = sum(1 for r in rows if (r["description_source"] or "heuristic") == "vision")
    return {"total": total, "with_transcript": with_transcript, "with_vision": with_vision}


def embed_episode_scenes(episode_id: int | None = None, model: str = EMBED_MODEL, batch_size: int = 32) -> dict[str, int]:
    """Compute and store embeddings for unembedded scenes in SQLite using batched /api/embed."""
    db.init_db()
    with db.connect() as conn:
        if episode_id is not None:
            rows = conn.execute(
                "SELECT id, tag, duration_sec, audio_rms, brightness, motion_score, cut_score, transcript, description "
                "FROM scenes WHERE episode_id = ? AND embedding_json IS NULL",
                (episode_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, tag, duration_sec, audio_rms, brightness, motion_score, cut_score, transcript, description "
                "FROM scenes WHERE embedding_json IS NULL"
            ).fetchall()

    texts, ids = [], []
    for row in rows:
        mot = row["motion_score"] or 0.0
        parts = [
            f"tag: {row['tag']}",
            f"duration: {row['duration_sec']:.1f}s",
            f"motion: {'high action' if mot > 18 else 'moderate' if mot > 8 else 'low static'} ({mot:.1f})",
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
    """Semantic cosine-similarity search across all analyzed episodes (checks both source & archived paths)."""
    q_vec = np.array(_embed_text(query, model=model), dtype=np.float32)
    q_norm = np.linalg.norm(q_vec) + 1e-8

    sql = """
        SELECT s.id, s.episode_id, e.anime_name, e.episode_title, e.source_path, e.archived_path, e.duration_sec AS ep_duration,
               s.scene_index, s.start_sec, s.end_sec, s.duration_sec,
               s.audio_rms, s.brightness, s.motion_score, s.tag, s.keyframe_path, s.transcript, s.description, s.embedding_json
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
        try:
            item["resolved_path"] = db.resolve_episode_source(item)
        except FileNotFoundError:
            item["resolved_path"] = None
        scored.append(item)

    scored.sort(key=lambda x: x["similarity"], reverse=True)
    return scored[:top_k]


def build_cross_episode_manifest(
    query: str, anime_name: str | None = None, n_clips: int = 10, beat_sec: float = 0.55
) -> dict[str, Any]:
    """Return a validated cross-episode montage manifest with resolved source/archived paths."""
    hits = search_scenes(query, anime_name=anime_name, top_k=max(n_clips * 3, 20))
    selected = []
    for h in hits:
        if not h.get("resolved_path"):
            continue
        if h["start_sec"] >= max(0.0, float(h["ep_duration"]) - beat_sec - 0.2):
            continue
        if all(not (c["episode_id"] == h["episode_id"] and abs(c["start_sec"] - h["start_sec"]) < 2.0) for c in selected):
            selected.append({
                "episode_id": h["episode_id"],
                "anime_name": h["anime_name"],
                "video_path": h["resolved_path"],
                "start_sec": round(float(h["start_sec"]), 2),
                "tag": h["tag"],
                "similarity": h["similarity"],
                "bw": (len(selected) % 3 == 2),
            })
        if len(selected) >= n_clips:
            break

    return {
        "schema_version": "1.0",
        "scope": "cross_episode",
        "query": query,
        "anime_filter": anime_name,
        "beat_sec": beat_sec,
        "end_card": (anime_name or "ANIMECUT").upper()[:16],
        "clips": selected,
    }


def collection_readiness(anime_name: str | None = None, expected_episodes: int | None = None) -> dict[str, Any]:
    """Track cross-episode completeness: distinguishes analysis_ready from collection_complete."""
    with db.connect() as conn:
        if anime_name:
            eps = conn.execute("SELECT status FROM episodes WHERE anime_name = ?", (anime_name,)).fetchall()
            scenes = conn.execute(
                "SELECT s.embedding_json, s.transcript, s.description_source FROM scenes s "
                "JOIN episodes e ON e.id = s.episode_id WHERE e.anime_name = ?",
                (anime_name,),
            ).fetchall()
        else:
            eps = conn.execute("SELECT status FROM episodes").fetchall()
            scenes = conn.execute("SELECT embedding_json, transcript, description_source FROM scenes").fetchall()
    total_ep = len(eps)
    analyzed_ep = sum(1 for e in eps if e["status"] in ("analyzed", "archived"))
    total_sc = len(scenes)
    emb = sum(1 for s in scenes if s["embedding_json"])
    tr = sum(1 for s in scenes if s["transcript"])
    vis = sum(1 for s in scenes if (s["description_source"] or "heuristic") == "vision")
    emb_pct = round(100.0 * emb / total_sc, 1) if total_sc else 0.0
    analysis_ready = (analyzed_ep >= 1 and emb > 0)
    collection_complete = bool(
        expected_episodes is not None
        and total_ep >= expected_episodes
        and analyzed_ep == total_ep
        and emb_pct == 100.0
    )
    return {
        "anime_filter": anime_name or "all",
        "episodes_total": total_ep,
        "episodes_analyzed": analyzed_ep,
        "expected_episodes": expected_episodes,
        "scenes_total": total_sc,
        "embedded_pct": emb_pct,
        "transcript_pct": round(100.0 * tr / total_sc, 1) if total_sc else 0.0,
        "vision_pct": round(100.0 * vis / total_sc, 1) if total_sc else 0.0,
        "analysis_ready": analysis_ready,
        "collection_complete": collection_complete,
    }


def validate_manifest(manifest: dict[str, Any], beat_sec: float | None = None) -> tuple[list[dict], list[str]]:
    """Validate source existence, timestamp bounds vs duration, and readable frame count."""
    need_dur = float(beat_sec if beat_sec is not None else manifest.get("beat_sec", 0.55))
    probe_cache: dict[str, dict] = {}
    valid: list[dict] = []
    skipped: list[str] = []

    for idx, c in enumerate(manifest.get("clips", [])):
        vp = c.get("video_path")
        if not vp or not Path(vp).exists():
            ep_id = c.get("episode_id")
            resolved = None
            if ep_id:
                eps = [e for e in db.list_episodes() if e["id"] == ep_id]
                if eps:
                    try:
                        resolved = db.resolve_episode_source(eps[0])
                    except FileNotFoundError:
                        resolved = None
            if not resolved:
                skipped.append(f"clip#{idx}: missing source video")
                continue
            vp = resolved

        if vp not in probe_cache:
            try:
                probe_cache[vp] = eng.probe_video(vp)
            except Exception as exc:
                skipped.append(f"clip#{idx}: ffprobe failed ({exc})")
                continue

        meta = probe_cache[vp]
        start_s = float(c.get("start_sec", 0.0))
        if start_s < 0.0 or start_s + need_dur > float(meta["duration"]):
            skipped.append(f"clip#{idx}: out of bounds ({start_s:.2f}+{need_dur:.2f}s > {meta['duration']:.2f}s)")
            continue

        # Verify at least 50% of needed frames are actually readable
        cap = cv2.VideoCapture(vp)
        cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
        min_frames = max(2, int(need_dur * float(meta["fps"]) * 0.5))
        got = 0
        for _ in range(min_frames):
            ok, _ = cap.read()
            if not ok:
                break
            got += 1
        cap.release()
        if got < min_frames:
            skipped.append(f"clip#{idx}: insufficient readable frames ({got}/{min_frames})")
            continue

        c_copy = dict(c)
        c_copy["video_path"] = vp
        valid.append(c_copy)

    if skipped:
        logger.warning("Manifest validation skipped %d clip(s): %s", len(skipped), "; ".join(skipped))
    return valid, skipped


def render_cross_episode(
    manifest: dict[str, Any],
    width: int = 1080,
    height: int = 1920,
    fps: int = 60,
    music_path: str | None = None,
    use_nvenc: bool = True,
    progress_cb=None,
) -> dict[str, Any]:
    """Validate manifest, render multi-source compilation, verify MP4, and record in SQLite."""
    valid_clips, skipped = validate_manifest(manifest)
    if not valid_clips:
        raise ValueError(f"No valid playable clips found in manifest (skipped: {skipped}).")

    anime_label = manifest.get("anime_filter") or "crossover"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = archive.organized_export_path(
        anime_name=anime_label,
        episode_label="cross_episode",
        category="compilation",
        filename=f"xep_{ts}.mp4",
    )
    eng.render_cross_episode_reel(
        clips=valid_clips,
        out_path=str(out_path),
        title_text=manifest.get("query", "CROSSOVER")[:26],
        end_card=manifest.get("end_card", "ANIMECUT"),
        beat_sec=float(manifest.get("beat_sec", 0.55)),
        music_path=music_path,
        width=width,
        height=height,
        fps=fps,
        use_nvenc=use_nvenc,
        progress_cb=progress_cb,
    )
    ok, rdur, rbytes, issues = archive.verify_reel(str(out_path))
    db.record_reel(
        scope="cross_episode",
        anime_name=anime_label,
        episode_id=None,
        category="compilation",
        output_path=str(out_path),
        duration_sec=rdur,
        size_bytes=rbytes,
        plan_json=json.dumps({**manifest, "clips": valid_clips}),
        verified=ok,
    )
    db.log_job("cross_render", "ok" if ok else "error", f"{len(valid_clips)} clips -> {out_path.name} verified={ok} issues={issues}")
    return {
        "output_path": str(out_path),
        "verified": ok,
        "issues": issues,
        "clips_used": len(valid_clips),
        "duration_sec": round(rdur, 2),
        "size_mb": round(rbytes / 1e6, 2),
    }
