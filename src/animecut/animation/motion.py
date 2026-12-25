"""Motion-Comic Animation Engine: camera movement, shake, impact frames, particles, and captions."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from animecut.core.media import check_nvenc, ffmpeg_bin


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _wrap_text(text: str, max_chars: int = 34) -> list[str]:
    words = text.split()
    lines, cur = [], []
    cur_len = 0
    for w in words:
        if cur and cur_len + len(w) + 1 > max_chars:
            lines.append(" ".join(cur))
            cur, cur_len = [w], len(w)
        else:
            cur.append(w)
            cur_len += len(w) + (1 if len(cur) > 1 else 0)
    if cur:
        lines.append(" ".join(cur))
    return lines[:3]


def _build_caption_rgba(speaker: str | None, text: str | None, width: int) -> np.ndarray | None:
    if not text:
        return None
    h = 240
    img = Image.new("RGBA", (width, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    lines = _wrap_text(text, max_chars=34)
    draw.rounded_rectangle([36, 20, width - 36, h - 20], radius=18, fill=(10, 12, 18, 195), outline=(255, 255, 255, 90), width=2)
    y = 38
    if speaker:
        draw.text((64, y), speaker.upper(), font=_font(28), fill=(255, 210, 75, 255))
        y += 38
    for ln in lines:
        draw.text((64, y), ln, font=_font(36), fill=(255, 255, 255, 255))
        y += 44
    return np.array(img)


def _overlay_rgba(bg_bgr: np.ndarray, ov_rgba: np.ndarray, y_top: int) -> np.ndarray:
    oh, ow = ov_rgba.shape[:2]
    y1 = min(bg_bgr.shape[0], y_top + oh)
    h_use = y1 - y_top
    if h_use <= 0:
        return bg_bgr
    patch = ov_rgba[:h_use, :bg_bgr.shape[1]]
    alpha = patch[:, :, 3:4].astype(np.float32) / 255.0
    rgb = patch[:, :, [2, 1, 0]].astype(np.float32)
    roi = bg_bgr[y_top:y1, :patch.shape[1]].astype(np.float32)
    bg_bgr[y_top:y1, :patch.shape[1]] = (rgb * alpha + roi * (1.0 - alpha)).astype(np.uint8)
    return bg_bgr


def animate_shot_to_clip(
    shot: dict[str, Any],
    out_clip: Path,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    burn_captions: bool = True,
    use_nvenc: bool = True,
) -> Path:
    """Animate a single illustrated panel using scene-matched motion-comic camera work."""
    if out_clip.exists() and out_clip.stat().st_size > 20_000:
        return out_clip  # Cached

    src_path = shot.get("image_path")
    if not src_path or not Path(src_path).exists():
        raise FileNotFoundError(f"Shot image missing for {shot['shot_id']}: {src_path}")

    base = cv2.imread(str(src_path))
    if base is None:
        raise RuntimeError(f"Failed to read shot image: {src_path}")

    dur = max(0.8, float(shot.get("duration_sec", 3.0)))
    n_frames = max(1, int(round(dur * fps)))
    move = shot.get("camera_movement", "slow_push_in")
    is_action = shot.get("shot_type") == "action" or shot.get("emotional_tone") in ("action", "intense")

    # Resize base slightly larger than canvas for smooth panning & zoom
    bh, bw = base.shape[:2]
    cover = max(width / bw, height / bh) * 1.18
    src_big = cv2.resize(base, (int(bw * cover), int(bh * cover)), interpolation=cv2.INTER_LINEAR)
    sh, sw = src_big.shape[:2]

    caption = _build_caption_rgba(shot.get("dialogue_speaker"), shot.get("dialogue_text"), width) if burn_captions else None
    rng = np.random.default_rng(abs(hash(shot["shot_id"])) % (2**31))
    # Subtle drifting atmospheric dust/ember particles
    particles = [
        [float(rng.uniform(0, width)), float(rng.uniform(0, height)), float(rng.uniform(0.6, 2.2)), int(rng.integers(2, 5))]
        for _ in range(18 if not is_action else 28)
    ]

    nvenc_ok = use_nvenc and check_nvenc()
    vcodec = (
        ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21"]
        if nvenc_ok
        else ["-c:v", "libx264", "-preset", "medium", "-crf", "19"]
    )
    out_clip.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "bgr24", "-r", str(fps),
        "-i", "-", *vcodec, "-pix_fmt", "yuv420p", str(out_clip),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i in range(n_frames):
            t = i / max(1, n_frames - 1)
            # Smooth ease-in-out
            e = t * t * (3.0 - 2.0 * t)
            zoom = 1.0
            dx, dy = 0.0, 0.0
            if "zoom" in move or "push" in move:
                zoom = 1.0 + (0.10 if not is_action else 0.16) * e
            if "pull" in move:
                zoom = 1.12 - 0.12 * e
            if "pan" in move or "drift" in move:
                dx = (e - 0.5) * (sw - width) * 0.45
            if "parallax" in move:
                dy = (e - 0.5) * (sh - height) * 0.30
            if is_action or "shake" in move:
                amp = 14.0 * math.exp(-i / max(1.0, fps * 0.25))
                dx += float(rng.uniform(-amp, amp))
                dy += float(rng.uniform(-amp, amp))

            zw, zh = int(sw * zoom), int(sh * zoom)
            frame_big = cv2.resize(src_big, (zw, zh), interpolation=cv2.INTER_LINEAR) if abs(zoom - 1.0) > 0.002 else src_big
            cx = max(0, min(zw - width, int((zw - width) * 0.5 + dx)))
            cy = max(0, min(zh - height, int((zh - height) * 0.5 + dy)))
            frame = frame_big[cy:cy + height, cx:cx + width].copy()

            # Atmospheric drifting particles
            for pt in particles:
                pt[1] = (pt[1] - pt[2]) % height
                pt[0] = (pt[0] + math.sin(i * 0.05 + pt[2]) * 0.6) % width
                col = (200, 230, 255) if not is_action else (120, 210, 255)
                cv2.circle(frame, (int(pt[0]), int(pt[1])), pt[3], col, -1)

            # Impact flash on cold open or action entry frame
            if (is_action or shot.get("is_cold_open")) and i == 0:
                frame = np.clip(frame.astype(np.float32) * 0.5 + 150.0, 0, 255).astype(np.uint8)
            elif (is_action or shot.get("is_cold_open")) and i == 1:
                frame = np.clip(frame.astype(np.float32) * 0.8 + 60.0, 0, 255).astype(np.uint8)

            # Fade-in/out subtle edge softening
            if caption is not None:
                frame = _overlay_rgba(frame, caption, height - 290)

            proc.stdin.write(frame.tobytes())

        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"FFmpeg animation encode failed for {shot['shot_id']}")
    except Exception:
        proc.kill()
        raise
    return out_clip
