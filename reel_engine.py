"""
Reusable Anime Edit Reel Engine
Powers both CLI scripts and the local Gradio web interface (app.py).
Uses FFmpeg (with optional RTX 3050 h264_nvenc), OpenCV, Pillow, NumPy,
Whisper (optional), and local Ollama (via httpx) guided by style_sheet.md.
"""

import json
import math
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WORKSPACE = Path(__file__).resolve().parent
RAW_DIR = WORKSPACE / "raw videos"
STYLE_DIR = WORKSPACE / "style reference"
EXPORT_DIR = WORKSPACE / "export"
MUSIC_DIR = WORKSPACE / "music"
STYLE_SHEET_PATH = STYLE_DIR / "style_sheet.md"

for d in (RAW_DIR, STYLE_DIR, EXPORT_DIR, MUSIC_DIR):
    d.mkdir(parents=True, exist_ok=True)

OLLAMA_URL = "http://localhost:11434"


# ---------------------------------------------------------------------------
# Tool Discovery
# ---------------------------------------------------------------------------
def find_bin(name: str) -> str:
    p = shutil.which(name)
    if p:
        return p
    winget = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if winget.exists():
        for match in winget.rglob(f"{name}.exe"):
            return str(match)
    raise RuntimeError(f"{name}.exe not found in PATH or WinGet packages")


FFMPEG = find_bin("ffmpeg")
FFPROBE = find_bin("ffprobe")


def check_nvenc() -> bool:
    """Return True if h264_nvenc actually initializes on the GPU."""
    try:
        r = subprocess.run(
            [
                FFMPEG, "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=black:s=256x256:d=0.1",
                "-c:v", "h264_nvenc", "-f", "null", "-",
            ],
            capture_output=True,
            timeout=10,
        )
        return r.returncode == 0
    except Exception:
        return False


def probe_video(video_path: str) -> dict:
    r = subprocess.run(
        [
            FFPROBE, "-v", "quiet", "-print_format", "json",
            "-show_format", "-show_streams", video_path,
        ],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(r.stdout)
    dur = float(info["format"]["duration"])
    w, h, fps = 1280, 720, 24.0
    has_audio = False
    for s in info.get("streams", []):
        if s.get("codec_type") == "video":
            w = int(s.get("width", 1280))
            h = int(s.get("height", 720))
            fr = s.get("r_frame_rate", "24/1")
            if "/" in fr:
                num, den = fr.split("/")
                fps = float(num) / max(1.0, float(den))
            else:
                fps = float(fr)
        elif s.get("codec_type") == "audio":
            has_audio = True
    return {"duration": dur, "width": w, "height": h, "fps": fps, "has_audio": has_audio}


# ---------------------------------------------------------------------------
# Audio Peak Scan & Optional Whisper Transcript
# ---------------------------------------------------------------------------
def scan_audio_peaks(video_path: str, top_k: int = 10) -> str:
    """Fast 16kHz mono RMS energy scan to locate hype fight windows & quiet->loud jumps."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
    try:
        subprocess.run(
            [
                FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", wav_path,
            ],
            check=True,
        )
        with wave.open(wav_path, "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        dur = len(data) / sr
        win = sr * 10
        step = sr * 5
        rms = [float(np.sqrt(np.mean(data[i:i + win] ** 2))) for i in range(0, max(1, len(data) - win), step)]

        loud = sorted([(r, idx * 5) for idx, r in enumerate(rms)], reverse=True)[:top_k]
        jumps = []
        for i in range(2, len(rms) - 2):
            pre = float(np.mean(rms[max(0, i - 3):i]))
            post = float(np.mean(rms[i:i + 3]))
            if post > 0.08:
                jumps.append((post - pre, i * 5, pre, post))
        jumps.sort(reverse=True)

        lines = [f"Episode duration: {dur:.1f}s ({dur / 60:.2f} min)"]
        lines.append("Loudest 10s action windows:")
        for r, s in loud:
            lines.append(f"  - {s}s ({s // 60:02d}:{s % 60:02d}) rms={r:.3f}")
        lines.append("Strongest quiet->loud jumps:")
        for d, s, pre, post in jumps[:6]:
            lines.append(f"  - {s}s ({s // 60:02d}:{s % 60:02d}) pre={pre:.3f} -> post={post:.3f} ({d:+.3f})")
        return "\n".join(lines)
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


def transcribe_slice(video_path: str, start_sec: float, duration_sec: float, model_name: str = "tiny") -> str:
    """Transcribe a slice of the episode using Whisper."""
    import whisper
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
    try:
        subprocess.run(
            [
                FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                "-ss", str(start_sec), "-t", str(duration_sec),
                "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", wav_path,
            ],
            check=True,
        )
        model = whisper.load_model(model_name)
        res = model.transcribe(wav_path, fp16=False)
        lines = []
        for seg in res.get("segments", []):
            s = start_sec + seg["start"]
            e = start_sec + seg["end"]
            lines.append(f"[{s:.1f}s - {e:.1f}s] {seg['text'].strip()}")
        return "\n".join(lines) if lines else "(No speech detected)"
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


# ---------------------------------------------------------------------------
# Local Ollama Planner
# ---------------------------------------------------------------------------
def list_ollama_models() -> list[str]:
    try:
        r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5.0)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        # Exclude embedding-only models
        models = [m for m in models if "embed" not in m.lower()]
        return models
    except Exception:
        return []


def load_style_sheet() -> str:
    if STYLE_SHEET_PATH.exists():
        return STYLE_SHEET_PATH.read_text(encoding="utf-8")
    return "Two-act anime edit: 15-20s dialogue buildup with pre-drop dip, then 6s 100 BPM beat-drop montage with flashes and B&W flips."


def default_plan(video_dur: float = 1390.0, end_card: str = "ELYMAS") -> dict:
    """Fallback/starter JSON plan modeled directly after the Episode 26 reel."""
    return {
        "act1_start": 648.6,
        "act1_end": 667.0,
        "beat_sec": 0.60,
        "watermark": "HEAVY KNIGHT",
        "end_card": end_card,
        "end_card_sec": 1.3,
        "captions": [
            {"start": 0.15, "end": 2.40, "setup": "I'M AMAZED YOU",       "hero": "DEFEATED",           "glow_rgb": [255, 190, 45],  "rgb_split": True},
            {"start": 2.40, "end": 4.85, "setup": "THE MONSTER I COULD",  "hero": "DO NOTHING AGAINST", "glow_rgb": [220, 220, 240], "rgb_split": False},
            {"start": 5.20, "end": 6.70, "setup": "YOU FOUGHT THE",       "hero": "SKULL LORD",         "glow_rgb": [255, 45, 75],   "rgb_split": True},
            {"start": 6.70, "end": 8.35, "setup": "TOO...?",              "hero": "ALONE?",             "glow_rgb": [255, 200, 60],  "rgb_split": False},
            {"start": 8.65, "end": 11.40,"setup": "TOO GREAT A FOE FOR",  "hero": "THE OTHER THREE",    "glow_rgb": [200, 215, 255], "rgb_split": False},
            {"start": 11.40,"end": 14.30,"setup": "SO I CHALLENGED IT",   "hero": "ALONE",              "glow_rgb": [255, 185, 40],  "rgb_split": True},
            {"start": 14.55,"end": 16.50,"setup": "I'M ASHAMED TO ADMIT", "hero": "I DIDN'T STAND",     "glow_rgb": [80, 210, 255],  "rgb_split": False},
            {"start": 16.50,"end": 18.25,"setup": "A",                    "hero": "CHANCE",             "glow_rgb": [50, 220, 255],  "rgb_split": True},
        ],
        "drop_clips": [
            {"src_start": 1226.2, "bw": False},
            {"src_start": 1231.5, "bw": False},
            {"src_start": 1239.0, "bw": True},
            {"src_start": 1243.0, "bw": False},
            {"src_start": 1246.0, "bw": True},
            {"src_start": 1249.0, "bw": False},
            {"src_start": 1250.0, "bw": False},
            {"src_start": 179.5,  "bw": True},
            {"src_start": 1260.0, "bw": False},
            {"src_start": 1264.0, "bw": False},
        ],
    }


def generate_edit_plan(
    model: str,
    user_notes: str,
    video_dur: float,
    peaks_summary: str,
    transcript_text: str,
    end_card: str,
    watermark: str,
    beat_sec: float = 0.60,
) -> dict:
    style_text = load_style_sheet()[:3200]
    prompt = f"""You are an anime reel editor planning a strict JSON edit spec following this style sheet:

{style_text}

VIDEO INFO:
- Total duration: {video_dur:.1f} seconds
- Audio peak scan:
{peaks_summary or '(not scanned yet)'}

TRANSCRIPT / SUBTITLE CONTEXT:
{transcript_text or '(none provided)'}

USER DIRECTION:
{user_notes or 'Pick the most dramatic dialogue hook (15-20s) for Act 1, and 10 high-energy action clips for Act 2 beat drop.'}

Return ONLY valid JSON matching this exact schema (all timestamps MUST be between 0 and {max(1.0, video_dur - 2):.1f}):
{{
  "act1_start": <float seconds>,
  "act1_end": <float seconds, 14-22s after act1_start>,
  "beat_sec": {beat_sec},
  "watermark": "{watermark}",
  "end_card": "{end_card}",
  "end_card_sec": 1.3,
  "captions": [
    {{"start": <float rel to act1_start>, "end": <float rel to act1_start>, "setup": "<UPPERCASE SHORT>", "hero": "<1-3 WORD IMPACT>", "glow_rgb": [255, 190, 45], "rgb_split": true}}
  ],
  "drop_clips": [
    {{"src_start": <float seconds>, "bw": false}}
  ]
}}
Rules:
- Provide 6-9 two-tier captions covering act1 duration cleanly.
- Provide 8-12 drop_clips from the loudest action windows, setting "bw": true on ~1 out of 3 clips for manga contrast flips.
- Use color-coded glow_rgb: gold [255,190,45] for power, red [255,45,75] for danger/boss, cyan [50,220,255] for shock/speed, green [60,255,120] for heal/buff.
"""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.4},
    }
    r = httpx.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=180.0)
    r.raise_for_status()
    raw = r.json().get("response", "{}").strip()
    plan = json.loads(raw)
    return sanitize_plan(plan, video_dur, end_card, watermark, beat_sec)


def sanitize_plan(plan: dict, video_dur: float, end_card: str, watermark: str, beat_sec: float) -> dict:
    """Clamp timestamps and ensure required keys exist."""
    a1s = max(0.0, min(video_dur - 5.0, float(plan.get("act1_start", 0.0))))
    a1e = max(a1s + 3.0, min(video_dur - 0.5, float(plan.get("act1_end", a1s + 16.0))))
    a1_dur = a1e - a1s

    caps = []
    for c in plan.get("captions", []):
        cs = max(0.0, min(a1_dur - 0.2, float(c.get("start", 0.0))))
        ce = max(cs + 0.3, min(a1_dur, float(c.get("end", cs + 2.0))))
        rgb = c.get("glow_rgb", [255, 190, 45])
        if not (isinstance(rgb, list) and len(rgb) == 3):
            rgb = [255, 190, 45]
        caps.append({
            "start": round(cs, 2),
            "end": round(ce, 2),
            "setup": str(c.get("setup", "")).upper()[:34],
            "hero": str(c.get("hero", "")).upper()[:24],
            "glow_rgb": [int(max(0, min(255, x))) for x in rgb],
            "rgb_split": bool(c.get("rgb_split", False)),
        })

    drops = []
    for d in plan.get("drop_clips", []):
        src = max(0.0, min(video_dur - 1.5, float(d.get("src_start", 0.0))))
        drops.append({"src_start": round(src, 2), "bw": bool(d.get("bw", False))})
    if not drops:
        drops = [{"src_start": round(max(0.0, video_dur * 0.5 + i * 2.0), 2), "bw": (i % 3 == 2)} for i in range(8)]

    return {
        "act1_start": round(a1s, 2),
        "act1_end": round(a1e, 2),
        "beat_sec": round(max(0.25, min(1.2, float(plan.get("beat_sec", beat_sec)))), 2),
        "watermark": str(plan.get("watermark", watermark))[:24],
        "end_card": str(plan.get("end_card", end_card)).upper()[:16],
        "end_card_sec": round(max(0.5, min(3.0, float(plan.get("end_card_sec", 1.3)))), 2),
        "captions": caps,
        "drop_clips": drops,
    }


# ---------------------------------------------------------------------------
# Fonts & Overlays
# ---------------------------------------------------------------------------
def _load_font(candidates, size):
    for name in candidates:
        p = os.path.join(r"C:\Windows\Fonts", name)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _build_caption_overlay(setup_text, hero_text, glow_rgb, rgb_split, out_w, font_setup, font_hero):
    cw, ch = out_w, 380
    img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))

    halo = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    ImageDraw.Draw(halo).ellipse([cw // 2 - 420, 40, cw // 2 + 420, ch - 40], fill=(0, 0, 0, 155))
    img = Image.alpha_composite(img, halo.filter(ImageFilter.GaussianBlur(42)))

    draw = ImageDraw.Draw(img)
    sb = draw.textbbox((0, 0), setup_text, font=font_setup)
    sx, sy = (cw - (sb[2] - sb[0])) // 2, 78
    hb = draw.textbbox((0, 0), hero_text, font=font_hero)
    hx, hy = (cw - (hb[2] - hb[0])) // 2, 132

    glow = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    ImageDraw.Draw(glow).text((hx, hy), hero_text, font=font_hero, fill=(*glow_rgb, 235))
    glow = glow.filter(ImageFilter.GaussianBlur(18))
    img = Image.alpha_composite(img, glow)
    img = Image.alpha_composite(img, glow)

    if rgb_split:
        rl = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        ImageDraw.Draw(rl).text((hx - 5, hy), hero_text, font=font_hero, fill=(255, 40, 80, 175))
        cl = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        ImageDraw.Draw(cl).text((hx + 5, hy), hero_text, font=font_hero, fill=(40, 230, 255, 175))
        img = Image.alpha_composite(img, rl)
        img = Image.alpha_composite(img, cl)

    d = ImageDraw.Draw(img)
    d.text((sx + 2, sy + 2), setup_text, font=font_setup, fill=(0, 0, 0, 210))
    d.text((sx, sy), setup_text, font=font_setup, fill=(255, 255, 255, 255))
    d.text((hx, hy), hero_text, font=font_hero, fill=(255, 255, 255, 255),
           stroke_width=3, stroke_fill=(20, 20, 30, 230))
    return np.array(img)


def _composite_rgba(bg_bgr, overlay_rgba, cy_center, out_w, out_h, scale=1.0, alpha_mult=1.0):
    if alpha_mult <= 0.01:
        return bg_bgr
    oh, ow = overlay_rgba.shape[:2]
    if abs(scale - 1.0) > 0.01:
        ov = cv2.resize(overlay_rgba, (int(ow * scale), int(oh * scale)), interpolation=cv2.INTER_LINEAR)
    else:
        ov = overlay_rgba
    nw, nh = ov.shape[1], ov.shape[0]
    dx0, dy0 = (out_w - nw) // 2, int(cy_center - nh // 2)
    sx0, sy0 = max(0, -dx0), max(0, -dy0)
    dx1, dy1 = min(out_w, dx0 + nw), min(out_h, dy0 + nh)
    dx0, dy0 = max(0, dx0), max(0, dy0)
    if dx1 <= dx0 or dy1 <= dy0:
        return bg_bgr
    patch = ov[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    alpha = (patch[:, :, 3:4].astype(np.float32) / 255.0) * alpha_mult
    ov_bgr = patch[:, :, [2, 1, 0]].astype(np.float32)
    roi = bg_bgr[dy0:dy1, dx0:dx1].astype(np.float32)
    bg_bgr[dy0:dy1, dx0:dx1] = (ov_bgr * alpha + roi * (1.0 - alpha)).astype(np.uint8)
    return bg_bgr


def _synthesize_phonk(out_wav: str, act1_dur: float, beat_sec: float, n_beats: int, act3_dur: float, sr: int = 44100):
    total_dur = act1_dur + n_beats * beat_sec + act3_dur
    n_samples = int(total_dur * sr)
    t = np.arange(n_samples, dtype=np.float32) / sr
    L = np.zeros(n_samples, dtype=np.float32)
    R = np.zeros(n_samples, dtype=np.float32)
    rng = np.random.default_rng(42)

    act1_n = int(act1_dur * sr)
    t1 = t[:act1_n]
    drone = (
        0.10 * np.sin(2 * np.pi * 73.42 * t1)
        + 0.06 * np.sin(2 * np.pi * 110.0 * t1)
        + 0.035 * np.sin(2 * np.pi * 174.61 * t1 + 0.5 * np.sin(2 * np.pi * 0.4 * t1))
    )
    fade_in = np.clip(t1 / 0.5, 0, 1)
    dip = np.ones_like(t1)
    dip_start = max(0, int((act1_dur - 1.2) * sr))
    dip[dip_start:] = np.linspace(1.0, 0.15, act1_n - dip_start)
    riser_n = min(act1_n, int(0.8 * sr))
    rt = np.arange(riser_n, dtype=np.float32) / sr
    riser = 0.16 * np.sin(2 * np.pi * np.cumsum(120.0 * (8.0 ** (rt / max(0.1, riser_n / sr)))) / sr) * (rt / max(0.1, riser_n / sr)) ** 2
    L[:act1_n] += drone * fade_in * dip
    R[:act1_n] += drone * fade_in * dip
    L[act1_n - riser_n:act1_n] += riser
    R[act1_n - riser_n:act1_n] += riser

    riff = [587.33, 622.25, 698.46, 587.33, 523.25, 622.25, 783.99, 698.46]

    def add(start_i, sig, pan=0.0):
        end_i = min(n_samples, start_i + len(sig))
        if end_i <= start_i:
            return
        seg = sig[:end_i - start_i]
        L[start_i:end_i] += seg * (1.0 - max(0.0, pan))
        R[start_i:end_i] += seg * (1.0 + min(0.0, pan))

    for i in range(n_beats):
        bs = act1_n + int(i * beat_sec * sr)
        kn = int(0.45 * sr)
        kt = np.arange(kn, dtype=np.float32) / sr
        kick = np.tanh(np.sin(2 * np.pi * np.cumsum(165.0 * np.exp(-kt * 28.0) + 46.0) / sr) * np.exp(-kt * 5.8) * 3.4) * 0.85
        add(bs, kick)
        if i % 2 == 1:
            sn = int(0.18 * sr)
            st = np.arange(sn, dtype=np.float32) / sr
            add(bs, rng.standard_normal(sn).astype(np.float32) * np.exp(-st * 22.0) * 0.45 + np.sin(2 * np.pi * 210.0 * st) * np.exp(-st * 30.0) * 0.30)
        for sub in (0.0, beat_sec * 0.5):
            cn = int(0.22 * sr)
            ct = np.arange(cn, dtype=np.float32) / sr
            fq = riff[(i * 2 + (0 if sub == 0 else 1)) % len(riff)]
            cb = np.tanh((0.65 * np.sign(np.sin(2 * np.pi * fq * ct)) + 0.35 * np.sign(np.sin(2 * np.pi * fq * 1.48 * ct))) * 1.3) * np.exp(-ct * 16.0) * 0.28
            add(bs + int(sub * sr), cb, pan=-0.22 if sub == 0 else 0.22)
        for h in range(4):
            hn = int(0.045 * sr)
            ht = np.arange(hn, dtype=np.float32) / sr
            add(bs + int(h * beat_sec * 0.25 * sr), rng.standard_normal(hn).astype(np.float32) * np.exp(-ht * 65.0) * (0.14 if h % 2 == 0 else 0.09), pan=0.15 if h % 2 else -0.15)
        sub_n = int(beat_sec * sr)
        sub_t = np.arange(sub_n, dtype=np.float32) / sr
        sub_f = 55.0 if (i // 2) % 2 == 0 else 48.99
        add(bs, np.tanh(np.sin(2 * np.pi * sub_f * sub_t) * 2.2) * np.exp(-sub_t * 2.0) * 0.42)

    out_s = int((act1_dur + n_beats * beat_sec) * sr)
    out_n = max(1, n_samples - out_s)
    ot = np.arange(out_n, dtype=np.float32) / sr
    add(out_s, np.sin(2 * np.pi * (55.0 * np.exp(-ot * 1.5)) * ot) * np.exp(-ot * 2.6) * 0.72 + rng.standard_normal(out_n).astype(np.float32) * np.exp(-ot * 4.0) * 0.08)

    stereo = np.tanh(np.stack([L, R], axis=1) * 1.1)
    peak = np.max(np.abs(stereo)) + 1e-6
    stereo = (stereo / peak * 0.90 * 32767.0).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())


def render_reel(
    video_path: str,
    plan: dict,
    out_path: str,
    music_path: str | None = None,
    width: int = 1080,
    height: int = 1920,
    fps: int = 60,
    use_nvenc: bool = True,
    crop_bottom_pct: int = 23,
    progress_cb=None,
) -> str:
    """Render the full edit plan to out_path."""
    act1_start = float(plan["act1_start"])
    act1_end = float(plan["act1_end"])
    act1_dur = max(1.0, act1_end - act1_start)
    beat_sec = float(plan.get("beat_sec", 0.60))
    drop_clips = plan["drop_clips"]
    act2_dur = len(drop_clips) * beat_sec
    act3_dur = float(plan.get("end_card_sec", 1.3))
    total_dur = act1_dur + act2_dur + act3_dur
    beat_frames = max(1, int(round(beat_sec * fps)))

    panel_h = min(height, width)  # 1080x1080 centerpiece on 1080x1920, full height on near-square
    panel_y = max(0, (height - panel_h) // 2 - (40 if height > width + 200 else 0))

    font_setup = _load_font(["segoeuib.ttf", "arialbd.ttf"], 38)
    font_hero = _load_font(["impact.ttf", "arialbi.ttf", "segoeuib.ttf"], 84)
    font_card = _load_font(["impact.ttf", "arialbi.ttf", "segoeuib.ttf"], 118)
    font_small = _load_font(["segoeuib.ttf", "arialbd.ttf"], 32)

    tmp_dir = Path(tempfile.mkdtemp(prefix="reel_build_"))
    try:
        if progress_cb:
            progress_cb(0.04, "Preparing audio mix...")
        music_wav = str(tmp_dir / "music.wav")
        if music_path and os.path.exists(music_path):
            subprocess.run(
                [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                 "-i", music_path, "-t", f"{total_dur:.2f}", "-ar", "44100", "-ac", "2", music_wav],
                check=True,
            )
        else:
            _synthesize_phonk(music_wav, act1_dur, beat_sec, len(drop_clips), act3_dur)

        dlg_wav = str(tmp_dir / "dlg.wav")
        subprocess.run(
            [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
             "-ss", str(act1_start), "-t", str(act1_dur),
             "-i", video_path, "-vn", "-ac", "2", "-ar", "44100", dlg_wav],
            check=True,
        )
        mixed_wav = str(tmp_dir / "mixed.wav")
        fade_st = max(0.1, act1_dur - 0.45)
        pad_d = act2_dur + act3_dur + 0.5
        filt = (
            f"[0:a]highpass=f=90,volume=1.35,afade=t=out:st={fade_st:.2f}:d=0.45,apad=pad_dur={pad_d:.2f}[dlg];"
            f"[1:a]volume=0.85[mus];"
            f"[dlg][mus]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,"
            f"atrim=0:{total_dur:.2f},loudnorm=I=-10.5:TP=-0.8:LRA=11[out]"
        )
        subprocess.run(
            [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
             "-i", dlg_wav, "-i", music_wav, "-filter_complex", filt,
             "-map", "[out]", "-ar", "44100", "-ac", "2", mixed_wav],
            check=True,
        )

        # Build caption + watermark overlays
        captions = plan.get("captions", [])
        cap_overlays = [
            _build_caption_overlay(c["setup"], c["hero"], tuple(c["glow_rgb"]), c.get("rgb_split", False), width, font_setup, font_hero)
            for c in captions
        ]
        wm_img = Image.new("RGBA", (380, 70), (0, 0, 0, 0))
        wm_txt = plan.get("watermark", "")
        if wm_txt:
            wb = ImageDraw.Draw(wm_img).textbbox((0, 0), wm_txt, font=font_small)
            ImageDraw.Draw(wm_img).text(((380 - (wb[2] - wb[0])) // 2, 18), wm_txt, font=font_small, fill=(255, 255, 255, 130))
        wm_rgba = np.array(wm_img)

        def read_frames(src_start, dur):
            cap = cv2.VideoCapture(video_path)
            sfps = cap.get(cv2.CAP_PROP_FPS) or 23.976
            cap.set(cv2.CAP_PROP_POS_MSEC, src_start * 1000.0)
            need = int(math.ceil(dur * sfps)) + 2
            frs = []
            for _ in range(need):
                ok, fr = cap.read()
                if not ok:
                    break
                frs.append(fr)
            cap.release()
            if not frs:
                raise RuntimeError(f"Could not read frames at {src_start}s")
            return frs, sfps

        def compose(frame_bgr, zoom=1.0, dx=0, dy=0, strip_lb=False):
            fh, fw = frame_bgr.shape[:2]
            if strip_lb:
                top, bot = int(fh * 0.13), int(fh * 0.87)
                if frame_bgr[:top].mean() < 18 and frame_bgr[bot:].mean() < 18:
                    clean = frame_bgr[top:bot, :]
                else:
                    clean = frame_bgr[:int(fh * (1.0 - crop_bottom_pct / 100.0)), :]
            else:
                clean = frame_bgr[:int(fh * (1.0 - crop_bottom_pct / 100.0)), :]

            ch, cw = clean.shape[:2]
            if height > panel_h + 20:
                bg_small = cv2.resize(clean, (135, 240), interpolation=cv2.INTER_LINEAR)
                bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=5)
                canvas = (cv2.resize(bg_small, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32) * 0.32).astype(np.uint8)
            else:
                canvas = np.zeros((height, width, 3), dtype=np.uint8)

            fg_scale = max(width / cw, panel_h / ch) * zoom
            nw, nh = int(cw * fg_scale), int(ch * fg_scale)
            fg = cv2.resize(clean, (nw, nh), interpolation=cv2.INTER_CUBIC if zoom < 1.15 else cv2.INTER_LINEAR)
            fx = max(0, min(nw - width, (nw - width) // 2 + int(dx)))
            fy = max(0, min(nh - panel_h, (nh - panel_h) // 2 + int(dy)))
            canvas[panel_y:panel_y + panel_h, 0:width] = fg[fy:fy + panel_h, fx:fx + width]
            if height > panel_h + 20:
                cv2.line(canvas, (0, panel_y), (width, panel_y), (60, 60, 80), 2)
                cv2.line(canvas, (0, panel_y + panel_h), (width, panel_y + panel_h), (60, 60, 80), 2)
            return canvas

        if progress_cb:
            progress_cb(0.10, "Loading video segments...")
        act1_frames, act1_fps = read_frames(act1_start, act1_dur)
        drop_sets = [read_frames(d["src_start"], beat_sec + 0.15) for d in drop_clips]

        # Select GPU NVENC or CPU libx264
        nvenc_ok = use_nvenc and check_nvenc()
        vcodec_args = (
            ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"]
            if nvenc_ok
            else ["-c:v", "libx264", "-preset", "medium", "-crf", "18"]
        )
        cmd = [
            FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{width}x{height}", "-pix_fmt", "bgr24", "-r", str(fps),
            "-i", "-", "-i", mixed_wav,
            *vcodec_args,
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-c:a", "aac", "-b:a", "192k", "-shortest", out_path,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

        n1 = int(round(act1_dur * fps))
        n2 = len(drop_clips) * beat_frames
        n3 = int(round(act3_dur * fps))
        total_frames = n1 + n2 + n3
        done = 0
        lut_bw = np.clip(((np.arange(256) - 65.0) * 2.1) + 128.0, 0, 255).astype(np.uint8)
        rng = np.random.default_rng(7)

        try:
            for i in range(n1):
                t_rel = i / fps
                src_idx = min(len(act1_frames) - 1, int(t_rel * act1_fps))
                zoom = 1.00 + 0.06 * ((t_rel / act1_dur) ** 1.1)
                frame = compose(act1_frames[src_idx], zoom=zoom)
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.12, 0, 255)
                frame = np.clip((cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) - 127.5) * 1.06 + 127.5, 0, 255).astype(np.uint8)
                if t_rel > act1_dur - 1.2:
                    frame = (frame.astype(np.float32) * (1.0 - 0.18 * (t_rel - (act1_dur - 1.2)) / 1.2)).astype(np.uint8)
                for ci, c in enumerate(captions):
                    if c["start"] <= t_rel <= c["end"]:
                        age, rem = t_rel - c["start"], c["end"] - t_rel
                        pop = 1.0 + 0.16 * max(0.0, 1.0 - age / 0.16) ** 2
                        alpha = min(1.0, age / 0.08) * min(1.0, rem / 0.10)
                        frame = _composite_rgba(frame, cap_overlays[ci], panel_y + panel_h - 120, width, height, scale=pop, alpha_mult=alpha)
                        break
                if wm_txt:
                    frame = _composite_rgba(frame, wm_rgba, min(height - 50, panel_y + panel_h + 85), width, height, alpha_mult=0.72)
                proc.stdin.write(frame.tobytes())
                done += 1
                if progress_cb and done % 60 == 0:
                    progress_cb(0.12 + 0.84 * (done / total_frames), f"Rendering ({'NVENC' if nvenc_ok else 'CPU'}) {done}/{total_frames}...")

            for ci, (dmeta, (cframes, cfps)) in enumerate(zip(drop_clips, drop_sets)):
                is_bw = dmeta.get("bw", False)
                for f in range(beat_frames):
                    src_idx = min(len(cframes) - 1, int((f / fps) * cfps * 1.15))
                    punch = (1.0 - min(1.0, f / 12.0)) ** 2.2
                    shake = 16.0 * math.exp(-f / 5.5)
                    frame = compose(cframes[src_idx], zoom=1.02 + 0.18 * punch,
                                    dx=rng.uniform(-shake, shake), dy=rng.uniform(-shake, shake), strip_lb=True)
                    if is_bw:
                        gray = lut_bw[cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)]
                        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    else:
                        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
                        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.35, 0, 255)
                        frame = np.clip((cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) - 127.5) * 1.14 + 127.5, 0, 255).astype(np.uint8)
                    shift = int(12.0 * math.exp(-f / 4.0))
                    if shift >= 2:
                        b, g, r = cv2.split(frame)
                        frame = cv2.merge([np.roll(b, -shift, axis=1), g, np.roll(r, shift, axis=1)])
                    if f == 0:
                        frame = np.clip(frame.astype(np.float32) * 0.45 + 175.0, 0, 255).astype(np.uint8)
                    elif f == 1:
                        frame = np.clip(frame.astype(np.float32) * 0.75 + 75.0, 0, 255).astype(np.uint8)
                    if wm_txt:
                        frame = _composite_rgba(frame, wm_rgba, min(height - 50, panel_y + panel_h + 85), width, height, alpha_mult=0.55)
                    proc.stdin.write(frame.tobytes())
                    done += 1
                    if progress_cb and done % 60 == 0:
                        progress_cb(0.12 + 0.84 * (done / total_frames), f"Rendering drop {done}/{total_frames}...")

            # End Card
            yy, xx = np.mgrid[0:height, 0:width]
            dist = np.sqrt(((xx - width / 2) / (width * 0.6)) ** 2 + ((yy - height / 2) / (height * 0.35)) ** 2)
            glow_bg = np.clip(1.0 - dist, 0, 1) ** 2
            card_txt = plan.get("end_card", "EDIT")
            c_img = Image.new("RGBA", (width, 320), (0, 0, 0, 0))
            cd = ImageDraw.Draw(c_img)
            bb = cd.textbbox((0, 0), card_txt, font=font_card)
            tx, ty = (width - (bb[2] - bb[0])) // 2, 70
            cg = Image.new("RGBA", (width, 320), (0, 0, 0, 0))
            ImageDraw.Draw(cg).text((tx, ty), card_txt, font=font_card, fill=(215, 75, 255, 240))
            cg = cg.filter(ImageFilter.GaussianBlur(24))
            c_img = Image.alpha_composite(c_img, cg)
            c_img = Image.alpha_composite(c_img, cg)
            cd = ImageDraw.Draw(c_img)
            cd.text((tx - 4, ty), card_txt, font=font_card, fill=(255, 60, 130, 190))
            cd.text((tx + 4, ty), card_txt, font=font_card, fill=(80, 220, 255, 190))
            cd.text((tx, ty), card_txt, font=font_card, fill=(255, 255, 255, 255))
            c_rgba = np.array(c_img)

            for f in range(n3):
                p = f / max(1, n3 - 1)
                card = np.zeros((height, width, 3), dtype=np.uint8)
                pulse = 0.8 + 0.2 * math.sin(f * 0.35)
                card[:, :, 0] = (glow_bg * 125 * pulse).astype(np.uint8)
                card[:, :, 1] = (glow_bg * 18 * pulse).astype(np.uint8)
                card[:, :, 2] = (glow_bg * 145 * pulse).astype(np.uint8)
                lrng = np.random.default_rng(100 + f // 3)
                for _ in range(4):
                    x, y = int(lrng.integers(80, max(81, width - 80))), int(height // 2 + lrng.integers(-220, 220))
                    pts = [(x, y)]
                    for _ in range(8):
                        x += int(lrng.integers(-90, 90))
                        y += int(lrng.integers(-40, 40))
                        pts.append((x, y))
                    for j in range(len(pts) - 1):
                        cv2.line(card, pts[j], pts[j + 1], (255, 90, 235), 3, cv2.LINE_AA)
                        cv2.line(card, pts[j], pts[j + 1], (255, 220, 255), 1, cv2.LINE_AA)
                scale = 1.18 - 0.18 * (1.0 - (1.0 - p) ** 3)
                fade = 1.0 if p < 0.78 else max(0.0, (1.0 - p) / 0.22)
                card = _composite_rgba(card, c_rgba, height // 2, width, height, scale=scale, alpha_mult=fade)
                if f == 0:
                    card = np.clip(card.astype(np.float32) + 120.0, 0, 255).astype(np.uint8)
                proc.stdin.write(card.tobytes())
                done += 1

            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("FFmpeg render failed")
        except Exception:
            proc.kill()
            raise

        if progress_cb:
            progress_cb(1.0, f"Done! ({'NVENC' if nvenc_ok else 'CPU'})")
        return out_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def render_cross_episode_reel(
    clips: list[dict],
    out_path: str,
    title_text: str = "CROSSOVER EDIT",
    end_card: str = "ANIMECUT",
    beat_sec: float = 0.55,
    end_card_sec: float = 1.3,
    music_path: str | None = None,
    width: int = 1080,
    height: int = 1920,
    fps: int = 60,
    use_nvenc: bool = True,
    crop_bottom_pct: int = 23,
    progress_cb=None,
) -> str:
    """Render a multi-source montage stitching validated clips from multiple episodes."""
    if not clips:
        raise ValueError("No valid clips supplied for cross-episode render.")

    beat_frames = max(1, int(round(beat_sec * fps)))
    n_clips = len(clips)
    montage_dur = n_clips * beat_sec
    total_dur = montage_dur + end_card_sec
    panel_h = min(height, width)
    panel_y = max(0, (height - panel_h) // 2 - (40 if height > width + 200 else 0))

    font_card = _load_font(["impact.ttf", "arialbi.ttf", "segoeuib.ttf"], 112)
    font_small = _load_font(["segoeuib.ttf", "arialbd.ttf"], 34)

    tmp_dir = Path(tempfile.mkdtemp(prefix="xep_build_"))
    try:
        if progress_cb:
            progress_cb(0.05, "Preparing cross-episode audio...")
        music_wav = str(tmp_dir / "music.wav")
        if music_path and os.path.exists(music_path):
            subprocess.run(
                [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                 "-i", music_path, "-t", f"{total_dur:.2f}", "-ar", "44100", "-ac", "2", music_wav],
                check=True,
            )
        else:
            # Synthesize straight into the beat drop (short 0.05s lead-in)
            _synthesize_phonk(music_wav, 0.05, beat_sec, n_clips, end_card_sec)

        mixed_wav = str(tmp_dir / "mixed.wav")
        subprocess.run(
            [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
             "-i", music_wav, "-af", f"atrim=0:{total_dur:.2f},loudnorm=I=-10.5:TP=-0.8:LRA=11",
             "-ar", "44100", "-ac", "2", mixed_wav],
            check=True,
        )

        def read_clip(video_path: str, src_start: float, dur: float):
            cap = cv2.VideoCapture(video_path)
            sfps = cap.get(cv2.CAP_PROP_FPS) or 23.976
            cap.set(cv2.CAP_PROP_POS_MSEC, src_start * 1000.0)
            need = int(math.ceil(dur * sfps)) + 2
            frs = []
            for _ in range(need):
                ok, fr = cap.read()
                if not ok:
                    break
                frs.append(fr)
            cap.release()
            if not frs:
                raise RuntimeError(f"Could not read frames from {video_path} @ {src_start}s")
            return frs, sfps

        def compose(frame_bgr, zoom=1.0, dx=0, dy=0):
            fh, fw = frame_bgr.shape[:2]
            top, bot = int(fh * 0.13), int(fh * 0.87)
            if frame_bgr[:top].mean() < 18 and frame_bgr[bot:].mean() < 18:
                clean = frame_bgr[top:bot, :]
            else:
                clean = frame_bgr[:int(fh * (1.0 - crop_bottom_pct / 100.0)), :]
            ch, cw = clean.shape[:2]
            if height > panel_h + 20:
                bg_small = cv2.resize(clean, (135, 240), interpolation=cv2.INTER_LINEAR)
                bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=5)
                canvas = (cv2.resize(bg_small, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32) * 0.30).astype(np.uint8)
            else:
                canvas = np.zeros((height, width, 3), dtype=np.uint8)
            fg_scale = max(width / cw, panel_h / ch) * zoom
            nw, nh = int(cw * fg_scale), int(ch * fg_scale)
            fg = cv2.resize(clean, (nw, nh), interpolation=cv2.INTER_LINEAR)
            fx = max(0, min(nw - width, (nw - width) // 2 + int(dx)))
            fy = max(0, min(nh - panel_h, (nh - panel_h) // 2 + int(dy)))
            canvas[panel_y:panel_y + panel_h, 0:width] = fg[fy:fy + panel_h, fx:fx + width]
            if height > panel_h + 20:
                cv2.line(canvas, (0, panel_y), (width, panel_y), (60, 60, 80), 2)
                cv2.line(canvas, (0, panel_y + panel_h), (width, panel_y + panel_h), (60, 60, 80), 2)
            return canvas

        if progress_cb:
            progress_cb(0.12, f"Loading {n_clips} clips across episodes...")
        clip_sets = [read_clip(c["video_path"], float(c["start_sec"]), beat_sec + 0.15) for c in clips]

        wm_img = Image.new("RGBA", (520, 70), (0, 0, 0, 0))
        wm_txt = title_text.upper()[:28]
        wb = ImageDraw.Draw(wm_img).textbbox((0, 0), wm_txt, font=font_small)
        ImageDraw.Draw(wm_img).text(((520 - (wb[2] - wb[0])) // 2, 18), wm_txt, font=font_small, fill=(255, 255, 255, 160))
        wm_rgba = np.array(wm_img)

        nvenc_ok = use_nvenc and check_nvenc()
        vcodec_args = (
            ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"]
            if nvenc_ok
            else ["-c:v", "libx264", "-preset", "medium", "-crf", "18"]
        )
        cmd = [
            FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{width}x{height}", "-pix_fmt", "bgr24", "-r", str(fps),
            "-i", "-", "-i", mixed_wav,
            *vcodec_args,
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-c:a", "aac", "-b:a", "192k", "-shortest", out_path,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        lut_bw = np.clip(((np.arange(256) - 65.0) * 2.1) + 128.0, 0, 255).astype(np.uint8)
        rng = np.random.default_rng(13)
        n3 = int(round(end_card_sec * fps))
        total_frames = n_clips * beat_frames + n3
        done = 0

        try:
            for meta, (cframes, cfps) in zip(clips, clip_sets):
                is_bw = bool(meta.get("bw", False))
                for f in range(beat_frames):
                    src_idx = min(len(cframes) - 1, int((f / fps) * cfps * 1.15))
                    punch = (1.0 - min(1.0, f / 12.0)) ** 2.2
                    shake = 16.0 * math.exp(-f / 5.5)
                    frame = compose(cframes[src_idx], zoom=1.02 + 0.18 * punch,
                                    dx=rng.uniform(-shake, shake), dy=rng.uniform(-shake, shake))
                    if is_bw:
                        gray = lut_bw[cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)]
                        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    else:
                        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
                        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.35, 0, 255)
                        frame = np.clip((cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32) - 127.5) * 1.14 + 127.5, 0, 255).astype(np.uint8)
                    shift = int(12.0 * math.exp(-f / 4.0))
                    if shift >= 2:
                        b, g, r = cv2.split(frame)
                        frame = cv2.merge([np.roll(b, -shift, axis=1), g, np.roll(r, shift, axis=1)])
                    if f == 0:
                        frame = np.clip(frame.astype(np.float32) * 0.45 + 175.0, 0, 255).astype(np.uint8)
                    elif f == 1:
                        frame = np.clip(frame.astype(np.float32) * 0.75 + 75.0, 0, 255).astype(np.uint8)
                    frame = _composite_rgba(frame, wm_rgba, min(height - 50, panel_y + panel_h + 85), width, height, alpha_mult=0.65)
                    proc.stdin.write(frame.tobytes())
                    done += 1
                    if progress_cb and done % 60 == 0:
                        progress_cb(0.15 + 0.80 * (done / total_frames), f"Rendering cross-ep {done}/{total_frames}...")

            yy, xx = np.mgrid[0:height, 0:width]
            dist = np.sqrt(((xx - width / 2) / (width * 0.6)) ** 2 + ((yy - height / 2) / (height * 0.35)) ** 2)
            glow_bg = np.clip(1.0 - dist, 0, 1) ** 2
            card_txt = (end_card or "ANIMECUT").upper()[:16]
            c_img = Image.new("RGBA", (width, 320), (0, 0, 0, 0))
            cd = ImageDraw.Draw(c_img)
            bb = cd.textbbox((0, 0), card_txt, font=font_card)
            tx, ty = (width - (bb[2] - bb[0])) // 2, 70
            cg = Image.new("RGBA", (width, 320), (0, 0, 0, 0))
            ImageDraw.Draw(cg).text((tx, ty), card_txt, font=font_card, fill=(215, 75, 255, 240))
            cg = cg.filter(ImageFilter.GaussianBlur(24))
            c_img = Image.alpha_composite(c_img, cg)
            c_img = Image.alpha_composite(c_img, cg)
            cd = ImageDraw.Draw(c_img)
            cd.text((tx - 4, ty), card_txt, font=font_card, fill=(255, 60, 130, 190))
            cd.text((tx + 4, ty), card_txt, font=font_card, fill=(80, 220, 255, 190))
            cd.text((tx, ty), card_txt, font=font_card, fill=(255, 255, 255, 255))
            c_rgba = np.array(c_img)

            for f in range(n3):
                p = f / max(1, n3 - 1)
                card = np.zeros((height, width, 3), dtype=np.uint8)
                pulse = 0.8 + 0.2 * math.sin(f * 0.35)
                card[:, :, 0] = (glow_bg * 125 * pulse).astype(np.uint8)
                card[:, :, 1] = (glow_bg * 18 * pulse).astype(np.uint8)
                card[:, :, 2] = (glow_bg * 145 * pulse).astype(np.uint8)
                scale = 1.18 - 0.18 * (1.0 - (1.0 - p) ** 3)
                fade = 1.0 if p < 0.78 else max(0.0, (1.0 - p) / 0.22)
                card = _composite_rgba(card, c_rgba, height // 2, width, height, scale=scale, alpha_mult=fade)
                if f == 0:
                    card = np.clip(card.astype(np.float32) + 120.0, 0, 255).astype(np.uint8)
                proc.stdin.write(card.tobytes())

            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("FFmpeg cross-episode render failed")
        except Exception:
            proc.kill()
            raise

        if progress_cb:
            progress_cb(1.0, f"Done! ({'NVENC' if nvenc_ok else 'CPU'})")
        return out_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
