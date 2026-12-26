"""Retained & refactored FFmpeg/FFprobe/NVENC multimedia utilities."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


def find_bin(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    winget = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if winget.exists():
        for match in winget.rglob(f"{name}.exe"):
            return str(match)
    raise RuntimeError(f"{name} executable not found in PATH or WinGet packages.")


def ffmpeg_bin() -> str:
    return find_bin("ffmpeg")


def ffprobe_bin() -> str:
    return find_bin("ffprobe")


def check_nvenc() -> bool:
    """Return True if h264_nvenc actually initializes on the local GPU."""
    try:
        r = subprocess.run(
            [
                ffmpeg_bin(), "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=black:s=256x256:d=0.1",
                "-c:v", "h264_nvenc", "-f", "null", "-",
            ],
            capture_output=True,
            timeout=10,
        )
        return r.returncode == 0
    except Exception:
        return False


def probe_media(path: str | Path) -> dict[str, Any]:
    r = subprocess.run(
        [
            ffprobe_bin(), "-v", "quiet", "-print_format", "json",
            "-show_format", "-show_streams", str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(r.stdout)
    dur = float(info.get("format", {}).get("duration", 0.0))
    width, height, fps = 0, 0, 0.0
    has_audio, has_video = False, False
    for s in info.get("streams", []):
        ct = s.get("codec_type")
        if ct == "video":
            has_video = True
            width = int(s.get("width", 0))
            height = int(s.get("height", 0))
            fr = s.get("r_frame_rate", "30/1")
            if "/" in fr:
                n, d = fr.split("/")
                fps = float(n) / max(1.0, float(d))
            else:
                fps = float(fr)
        elif ct == "audio":
            has_audio = True
    return {
        "duration": dur,
        "width": width,
        "height": height,
        "fps": fps,
        "has_video": has_video,
        "has_audio": has_audio,
    }


def load_font(size: int):
    """Shared local font loader (Windows Segoe UI Bold / Arial Bold fallback)."""
    from PIL import ImageFont
    for candidate in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def get_vram_status() -> dict[str, Any]:
    """Query NVIDIA VRAM via nvidia-smi if present; safe no-op otherwise."""
    if not shutil.which("nvidia-smi"):
        return {"available": False}
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return {"available": False}
        name, total, free = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        return {"available": True, "name": name, "total_mb": int(total), "free_mb": int(free)}
    except Exception:
        return {"available": False}
