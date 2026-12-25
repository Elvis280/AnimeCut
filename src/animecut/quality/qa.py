"""Deep output QA validation for rendered motion-comic MP4s."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

from animecut.core.media import ffmpeg_bin, probe_media


def validate_output_video(video_path: str | Path, expected_min_dur: float = 1.0) -> dict[str, Any]:
    p = Path(video_path)
    issues: list[str] = []
    if not p.exists() or p.stat().st_size < 30_000:
        return {"ok": False, "path": str(p), "issues": ["output file missing or too small"]}

    meta = probe_media(p)
    dur = float(meta["duration"])
    if not meta["has_video"]:
        issues.append("missing video stream")
    if not meta["has_audio"]:
        issues.append("missing audio stream")
    if dur < expected_min_dur:
        issues.append(f"duration {dur:.2f}s below expected minimum {expected_min_dur:.2f}s")

    ff = ffmpeg_bin()
    bd = subprocess.run(
        [ff, "-hide_banner", "-i", str(p), "-vf", "blackdetect=d=0.4:pix_th=0.05", "-an", "-f", "null", "-"],
        capture_output=True, text=True, timeout=60,
    )
    black_total = sum(float(m) for m in re.findall(r"black_duration:([0-9.]+)", bd.stderr))
    if dur > 0 and black_total / dur > 0.35:
        issues.append(f"excessive black frames ({black_total:.1f}s / {dur:.1f}s)")

    return {
        "ok": len(issues) == 0,
        "path": str(p),
        "duration_sec": round(dur, 2),
        "size_mb": round(p.stat().st_size / 1e6, 2),
        "width": meta["width"],
        "height": meta["height"],
        "fps": round(meta["fps"], 2),
        "issues": issues,
    }
