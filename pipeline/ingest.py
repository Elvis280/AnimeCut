"""Input management: scan input/<anime>/ (and legacy raw videos/), validate, deduplicate, register."""

import hashlib
import os
import sys
from pathlib import Path

from . import db
from .config import INPUT_DIR, RAW_LEGACY_DIR, VIDEO_EXTENSIONS, ensure_directories, get_logger

# Reuse probe_video from root reel_engine.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import reel_engine as eng

logger = get_logger("ingest")


def full_file_hash(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Streaming full-file SHA-256 hash for collision-free duplicate detection."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


# Backward-compatible alias
fast_file_hash = full_file_hash


def _iter_candidate_files(include_legacy: bool = True):
    """Yield (anime_name, video_path) tuples from input/<anime>/ and optionally raw videos/."""
    ensure_directories()
    for anime_dir in sorted(INPUT_DIR.iterdir()):
        if anime_dir.is_dir():
            for f in sorted(anime_dir.iterdir()):
                if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS:
                    yield anime_dir.name, f
    # Files placed directly in input/
    for f in sorted(INPUT_DIR.iterdir()):
        if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS:
            yield "unsorted", f
    if include_legacy and RAW_LEGACY_DIR.exists():
        for f in sorted(RAW_LEGACY_DIR.iterdir()):
            if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS:
                yield "unsorted", f


def scan_and_register(include_legacy: bool = True) -> dict[str, int]:
    """Scan input directories, validate with ffprobe, and register new episodes in SQLite."""
    db.init_db()
    added, skipped, failed = 0, 0, 0

    for anime_name, path in _iter_candidate_files(include_legacy=include_legacy):
        try:
            if path.stat().st_size < 10_000:
                logger.warning("Skipping tiny/incomplete file: %s", path.name)
                skipped += 1
                continue

            fhash = fast_file_hash(path)
            existing = db.get_episode_by_hash(fhash)
            if existing:
                logger.info("Duplicate skipped (already episode #%s): %s", existing["id"], path.name)
                skipped += 1
                continue

            meta = eng.probe_video(str(path))
            if meta["duration"] < 1.0 or meta["width"] <= 0:
                raise ValueError(f"Invalid media stream metadata: {meta}")

            ep_id = db.register_episode(
                {
                    "file_hash": fhash,
                    "anime_name": anime_name,
                    "episode_title": path.stem,
                    "source_path": str(path.resolve()),
                    "file_size": path.stat().st_size,
                    "duration_sec": round(meta["duration"], 3),
                    "width": meta["width"],
                    "height": meta["height"],
                    "fps": round(meta["fps"], 3),
                    "has_audio": meta["has_audio"],
                }
            )
            db.log_job("ingest", "ok", f"Registered {path.name} ({anime_name})", episode_id=ep_id)
            logger.info("Registered episode #%d [%s] %s (%.1fs)", ep_id, anime_name, path.name, meta["duration"])
            added += 1
        except Exception as exc:
            failed += 1
            db.log_job("ingest", "error", f"{path.name}: {exc}")
            logger.error("Failed ingesting %s: %s", path.name, exc)

    return {"added": added, "skipped": skipped, "failed": failed}
