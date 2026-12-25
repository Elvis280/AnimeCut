"""Output organization, deep QA verification (black frames + audio), and safe source archiving."""

import re
import shutil
import subprocess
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


def verify_reel(reel_path: str, max_black_ratio: float = 0.40) -> tuple[bool, float, int, list[str]]:
    """Deep QA verification: stream integrity, duration, black-frame ratio, and mean audio volume."""
    issues: list[str] = []
    p = Path(reel_path)
    if not p.exists() or p.stat().st_size < 50_000:
        return False, 0.0, 0, ["file missing or too small"]

    try:
        meta = eng.probe_video(str(p))
        dur = float(meta["duration"])
        size = p.stat().st_size
        if dur < 1.0:
            issues.append(f"duration too short ({dur:.2f}s)")
        if meta["width"] <= 0 or meta["height"] <= 0:
            issues.append("invalid video dimensions")
        if not meta["has_audio"]:
            issues.append("missing audio stream")

        # Black-frame detection
        bd = subprocess.run(
            [eng.FFMPEG, "-hide_banner", "-i", str(p),
             "-vf", "blackdetect=d=0.3:pix_th=0.06", "-an", "-f", "null", "-"],
            capture_output=True, text=True, timeout=60,
        )
        black_total = sum(float(m) for m in re.findall(r"black_duration:([0-9.]+)", bd.stderr))
        if dur > 0 and (black_total / dur) > max_black_ratio:
            issues.append(f"excessive black frames ({black_total:.1f}s / {dur:.1f}s)")

        # Audio silence / mean volume check
        if meta["has_audio"]:
            vd = subprocess.run(
                [eng.FFMPEG, "-hide_banner", "-i", str(p),
                 "-af", "volumedetect", "-vn", "-f", "null", "-"],
                capture_output=True, text=True, timeout=60,
            )
            m = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", vd.stderr)
            if m and float(m.group(1)) < -55.0:
                issues.append(f"audio nearly silent (mean_volume={m.group(1)} dB)")

        return len(issues) == 0, dur, size, issues
    except Exception as exc:
        logger.error("Verification failed for %s: %s", reel_path, exc)
        return False, 0.0, 0, [f"exception: {exc}"]


def is_archive_eligible(episode_id: int) -> tuple[bool, str]:
    """Check whether an episode has at least one verified generated reel before archiving."""
    with db.connect() as conn:
        cnt = conn.execute(
            "SELECT COUNT(*) FROM reels WHERE episode_id = ? AND verified = 1",
            (episode_id,),
        ).fetchone()[0]
    if cnt >= 1:
        return True, f"{cnt} verified reel(s) exist"
    return False, "no verified reel exists yet for this episode"


def archive_episode_source(episode_id: int, force: bool = False) -> str:
    """Move an episode's source video to processed_sources/<anime>/ after verified processing."""
    eps = [e for e in db.list_episodes() if e["id"] == episode_id]
    if not eps:
        raise ValueError(f"Episode #{episode_id} not found")
    if not force:
        eligible, reason = is_archive_eligible(episode_id)
        if not eligible:
            raise RuntimeError(f"Archive blocked for episode #{episode_id}: {reason} (pass force=True to override)")
    ep = eps[0]
    src = Path(db.resolve_episode_source(ep))
    dest_dir = PROCESSED_DIR / ep["anime_name"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    if src.resolve() == dest.resolve():
        return str(dest)
    shutil.move(str(src), str(dest))

    db.update_episode_status(episode_id, "archived", archived_path=str(dest.resolve()))
    db.log_job("archive", "ok", f"Moved source to {dest} (force={force})", episode_id=episode_id)
    logger.info("Archived episode #%d -> %s", episode_id, dest)
    return str(dest)
