"""Output organization, verification, and safe source archiving."""

import shutil
from pathlib import Path

from . import db
from .config import EXPORT_DIR, PROCESSED_DIR, get_logger

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import reel_engine as eng

logger = get_logger("archive")


def organized_export_path(anime_name: str, episode_label: str, category: str, filename: str) -> Path:
    """Return export/<anime>/<episode>/<category>/<filename>."""
    safe = lambda s: "".join(c if c.isalnum() or c in ("-", "_", " ") else "_" for c in s).strip()[:48]
    out_dir = EXPORT_DIR / safe(anime_name) / safe(episode_label) / safe(category)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / filename


def verify_reel(reel_path: str) -> tuple[bool, float, int]:
    """Verify rendered reel exists, is non-empty, and has valid video stream via ffprobe."""
    p = Path(reel_path)
    if not p.exists() or p.stat().st_size < 50_000:
        return False, 0.0, 0
    try:
        meta = eng.probe_video(str(p))
        ok = meta["duration"] >= 1.0 and meta["width"] > 0 and meta["height"] > 0
        return ok, meta["duration"], p.stat().st_size
    except Exception as exc:
        logger.error("Verification failed for %s: %s", reel_path, exc)
        return False, 0.0, 0


def archive_episode_source(episode_id: int) -> str:
    """Move an episode's source video to processed_sources/<anime>/ after verified processing."""
    eps = [e for e in db.list_episodes() if e["id"] == episode_id]
    if not eps:
        raise ValueError(f"Episode #{episode_id} not found")
    ep = eps[0]
    src = Path(ep["source_path"])
    if not src.exists():
        raise FileNotFoundError(f"Source already missing: {src}")

    dest_dir = PROCESSED_DIR / ep["anime_name"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    shutil.move(str(src), str(dest))

    db.update_episode_status(episode_id, "archived", archived_path=str(dest.resolve()))
    db.log_job("archive", "ok", f"Moved source to {dest}", episode_id=episode_id)
    logger.info("Archived episode #%d -> %s", episode_id, dest)
    return str(dest)
