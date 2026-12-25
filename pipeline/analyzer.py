"""Automated episode analysis: scene cuts, audio RMS, motion score, optional Whisper & Ollama vision."""

import base64
import hashlib
import json
import re
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import cv2
import httpx
import numpy as np

from . import db
from .config import KEYFRAMES_DIR, LIBRARY_DIR, get_logger

VISION_CACHE_PATH = LIBRARY_DIR / "vision_cache.json"

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import reel_engine as eng

logger = get_logger("analyzer")
OLLAMA_URL = "http://localhost:11434"


def detect_scene_cuts(video_path: str, threshold: float = 0.30, max_cuts: int = 500) -> list[tuple[float, float]]:
    """Use FFmpeg scene score filter to detect cut timestamps -> list of (time_sec, score)."""
    cmd = [
        eng.FFMPEG, "-hide_banner", "-i", video_path,
        "-vf", f"select='gt(scene,{threshold})',metadata=print:file=-",
        "-an", "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    text = proc.stdout + "\n" + proc.stderr
    cuts: list[tuple[float, float]] = []
    last_pts: float | None = None
    for line in text.splitlines():
        m_pts = re.search(r"pts_time:([0-9.]+)", line)
        if m_pts:
            last_pts = float(m_pts.group(1))
        m_sc = re.search(r"lavfi\.scene_score=([0-9.]+)", line)
        if m_sc and last_pts is not None:
            cuts.append((round(last_pts, 3), round(float(m_sc.group(1)), 3)))
            last_pts = None
            if len(cuts) >= max_cuts:
                break
    return cuts


def compute_audio_envelope(video_path: str, bin_sec: float = 0.5) -> tuple[np.ndarray, float]:
    """Return (rms_per_bin, bin_sec) from 16kHz mono audio."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
    try:
        subprocess.run(
            [eng.FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
             "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", wav_path],
            check=True,
        )
        with wave.open(wav_path, "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        n_per_bin = max(1, int(sr * bin_sec))
        n_bins = max(1, len(data) // n_per_bin)
        trimmed = data[:n_bins * n_per_bin].reshape(n_bins, n_per_bin)
        rms = np.sqrt(np.mean(trimmed ** 2, axis=1))
        return rms, bin_sec
    finally:
        Path(wav_path).unlink(missing_ok=True)


def estimate_bpm(rms_env: np.ndarray, bin_sec: float = 0.5) -> float:
    """Lightweight onset autocorrelation BPM estimate from the RMS energy envelope."""
    if len(rms_env) < 16:
        return 100.0
    onset = np.maximum(0.0, np.diff(rms_env))
    if np.std(onset) < 1e-6:
        return 100.0
    onset = onset - np.mean(onset)
    ac = np.correlate(onset, onset, mode="full")[len(onset) - 1:]
    # Search lags between 75 BPM and 150 BPM
    min_lag = max(1, int((60.0 / 150.0) / bin_sec))
    max_lag = min(len(ac) - 1, int((60.0 / 75.0) / bin_sec))
    if max_lag <= min_lag:
        return 100.0
    best_lag = min_lag + int(np.argmax(ac[min_lag:max_lag + 1]))
    return round(60.0 / max(0.05, best_lag * bin_sec), 1)


def _sample_scene_visuals(
    cap: cv2.VideoCapture, start_s: float, end_s: float, save_path: Path | None
) -> tuple[float, float]:
    """Return (brightness, motion_score) by sampling 3 frames inside [start_s, end_s]."""
    dur = max(0.1, end_s - start_s)
    times = [start_s + dur * 0.2, start_s + dur * 0.5, start_s + dur * 0.8]
    grays = []
    mid_frame = None
    for i, t_sec in enumerate(times):
        cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        grays.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        if i == 1 or mid_frame is None:
            mid_frame = frame

    if not grays:
        return 0.0, 0.0
    brightness = float(np.mean(grays[len(grays) // 2]))
    diffs = [float(np.mean(cv2.absdiff(grays[i], grays[i + 1]))) for i in range(len(grays) - 1)]
    motion_score = float(np.mean(diffs)) if diffs else 0.0

    if save_path is not None and mid_frame is not None:
        h, w = mid_frame.shape[:2]
        tw = 320
        th = max(1, int(h * (tw / max(1, w))))
        thumb = cv2.resize(mid_frame, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(save_path), thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return brightness, motion_score


def _transcribe_full_episode(video_path: str, model_name: str = "tiny") -> list[dict]:
    """Run Whisper across the full episode and return timestamped segments."""
    import whisper
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
    try:
        subprocess.run(
            [eng.FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
             "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", wav_path],
            check=True,
        )
        model = whisper.load_model(model_name)
        res = model.transcribe(wav_path, fp16=False)
        return res.get("segments", [])
    finally:
        Path(wav_path).unlink(missing_ok=True)


def _load_vision_cache() -> dict[str, str]:
    if VISION_CACHE_PATH.exists():
        try:
            return json.loads(VISION_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_vision_cache(cache: dict[str, str]) -> None:
    VISION_CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def _describe_keyframe_vision(
    image_path: Path, vision_model: str, cache: dict[str, str], retries: int = 2
) -> str:
    """Ask a local Ollama vision model to describe a keyframe, with disk cache & retries."""
    raw_bytes = image_path.read_bytes()
    cache_key = f"{vision_model}:{hashlib.sha256(raw_bytes).hexdigest()[:16]}"
    if cache_key in cache:
        return cache[cache_key]

    img_b64 = base64.b64encode(raw_bytes).decode("ascii")
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            r = httpx.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": vision_model,
                    "prompt": "Describe this anime frame in 1 short sentence: characters, action, effects, mood.",
                    "images": [img_b64],
                    "stream": False,
                },
                timeout=90.0,
            )
            r.raise_for_status()
            desc = r.json().get("response", "").strip()[:240]
            if desc:
                cache[cache_key] = desc
            return desc
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise last_err or RuntimeError("vision request failed")


def detect_vision_model() -> str | None:
    """Auto-detect an installed Ollama vision model if present."""
    try:
        r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5.0)
        r.raise_for_status()
        for m in r.json().get("models", []):
            name = m.get("name", "").lower()
            if any(k in name for k in ("vl", "llava", "vision", "gemma3", "minicpm")):
                return m["name"]
    except Exception:
        pass
    return None


def analyze_episode(
    episode_id: int,
    scene_threshold: float = 0.30,
    force: bool = False,
    with_whisper: bool = False,
    whisper_model: str = "tiny",
    with_vision: bool = False,
    vision_model: str | None = None,
    vision_max_frames: int = 12,
) -> dict:
    """Analyze an episode once and cache scene metadata, motion, optional transcript & vision descriptions."""
    db.init_db()
    eps = [e for e in db.list_episodes() if e["id"] == episode_id]
    if not eps:
        raise ValueError(f"Episode #{episode_id} not found")
    ep = eps[0]

    if ep["status"] in ("analyzed", "archived") and not force:
        logger.info("Episode #%d already analyzed — skipping (use force=True to re-run).", episode_id)
        return {"episode_id": episode_id, "skipped": True, "scenes": len(db.get_scenes(episode_id))}

    try:
        video_path = db.resolve_episode_source(ep)
    except FileNotFoundError as exc:
        db.update_episode_status(episode_id, "error", error_message=str(exc))
        db.log_job("analyze", "error", str(exc), episode_id=episode_id)
        raise

    try:
        db.update_episode_status(episode_id, "analyzing")
        logger.info("Analyzing episode #%d: %s", episode_id, ep["episode_title"])

        dur = float(ep["duration_sec"])
        cuts = detect_scene_cuts(video_path, threshold=scene_threshold)
        rms_env, bin_sec = compute_audio_envelope(video_path) if ep["has_audio"] else (np.zeros(1), 0.5)

        segments = []
        if with_whisper and ep["has_audio"]:
            logger.info("Running Whisper (%s) on episode #%d...", whisper_model, episode_id)
            segments = _transcribe_full_episode(video_path, model_name=whisper_model)

        active_vision = vision_model or (detect_vision_model() if with_vision else None)
        if with_vision and not active_vision:
            logger.warning("No local Ollama vision model detected (e.g. qwen2.5vl:3b). Skipping visual captions.")

        # Merge micro-cuts < 0.8s
        boundaries: list[tuple[float, float]] = [(0.0, 0.0)]
        for ts, score in cuts:
            if ts - boundaries[-1][0] >= 0.8 and ts < dur - 0.5:
                boundaries.append((ts, score))
        boundaries.append((dur, 0.0))

        kf_dir = KEYFRAMES_DIR / f"ep_{episode_id}"
        kf_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(video_path)

        raw_scenes = []
        step_kf = max(1, (len(boundaries) - 1) // 60)

        for idx in range(len(boundaries) - 1):
            start_s, cut_score = boundaries[idx]
            end_s = boundaries[idx + 1][0]
            sdur = round(end_s - start_s, 3)

            b0 = max(0, min(len(rms_env) - 1, int(start_s / bin_sec)))
            b1 = max(b0 + 1, min(len(rms_env), int(end_s / bin_sec) + 1))
            avg_rms = float(np.mean(rms_env[b0:b1])) if len(rms_env) else 0.0

            save_kf = (idx % step_kf == 0)
            kf_path = kf_dir / f"scene_{idx:04d}.jpg" if save_kf else None
            brightness, motion_score = _sample_scene_visuals(cap, start_s, end_s, kf_path)

            # Match overlapping Whisper transcript lines to this scene
            tr_lines = [
                seg["text"].strip()
                for seg in segments
                if seg.get("end", 0) > start_s and seg.get("start", 0) < end_s and seg.get("text", "").strip()
            ]
            transcript = " ".join(tr_lines)[:400] if tr_lines else None

            raw_scenes.append({
                "scene_index": idx,
                "start_sec": round(start_s, 3),
                "end_sec": round(end_s, 3),
                "duration_sec": sdur,
                "audio_rms": round(avg_rms, 4),
                "brightness": round(brightness, 2),
                "motion_score": round(motion_score, 2),
                "cut_score": round(cut_score, 3),
                "keyframe_path": str(kf_path) if kf_path and kf_path.exists() else None,
                "transcript": transcript,
            })

        cap.release()

        # Combined multi-feature tagging (motion + audio + pacing + speech)
        rms_p70 = float(np.percentile([s["audio_rms"] for s in raw_scenes], 70)) if raw_scenes else 0.1
        mot_p70 = float(np.percentile([s["motion_score"] for s in raw_scenes], 70)) if raw_scenes else 15.0
        mot_p40 = float(np.percentile([s["motion_score"] for s in raw_scenes], 40)) if raw_scenes else 6.0

        # Choose at most vision_max_frames highest-signal keyframes for sequential vision captioning
        vision_targets: set[int] = set()
        if active_vision and vision_max_frames > 0:
            cands = [s for s in raw_scenes if s["keyframe_path"]]
            cands.sort(key=lambda s: (s["motion_score"] * 0.6 + s["audio_rms"] * 100.0 * 0.4), reverse=True)
            vision_targets = {s["scene_index"] for s in cands[:vision_max_frames]}
        vision_cache = _load_vision_cache() if vision_targets else {}

        scenes = []
        for s in raw_scenes:
            high_motion = s["motion_score"] >= mot_p70
            high_audio = s["audio_rms"] >= rms_p70
            has_speech = bool(s["transcript"])

            if high_motion and high_audio:
                tag = "action" if s["duration_sec"] <= 5.0 else "climax"
            elif high_motion and not has_speech:
                tag = "action"
            elif high_audio and has_speech and s["motion_score"] < mot_p70:
                tag = "dialogue_intense"
            elif s["motion_score"] < mot_p40 and not high_audio:
                tag = "calm"
            else:
                tag = "dialogue"

            desc = None
            desc_source = "heuristic"
            if active_vision and s["scene_index"] in vision_targets and s["keyframe_path"]:
                try:
                    desc = _describe_keyframe_vision(Path(s["keyframe_path"]), active_vision, vision_cache)
                    if desc:
                        desc_source = "vision"
                except Exception as exc:
                    logger.warning("Vision caption failed for scene %d: %s", s["scene_index"], exc)
            if not desc:
                desc = f"{tag} scene ({s['duration_sec']:.1f}s, mot={s['motion_score']:.1f}, rms={s['audio_rms']:.3f}, luma={s['brightness']:.0f})"

            s["tag"] = tag
            s["description"] = desc
            s["description_source"] = desc_source
            scenes.append(s)

        if vision_cache:
            _save_vision_cache(vision_cache)

        db.replace_scenes(episode_id, scenes)
        db.update_episode_status(episode_id, "analyzed", analyzed=True)
        n_action = sum(1 for s in scenes if s["tag"] in ("action", "climax"))
        msg = f"Indexed {len(scenes)} scenes ({n_action} action/climax, whisper={with_whisper}, vision={bool(active_vision)})"
        db.log_job("analyze", "ok", msg, episode_id=episode_id)
        logger.info("Episode #%d done: %s", episode_id, msg)
        return {
            "episode_id": episode_id, "skipped": False, "scenes": len(scenes),
            "action_scenes": n_action, "whisper": with_whisper, "vision": bool(active_vision),
        }
    except Exception as exc:
        db.update_episode_status(episode_id, "error", error_message=str(exc))
        db.log_job("analyze", "error", str(exc), episode_id=episode_id)
        logger.error("Failed analyzing episode #%d: %s", episode_id, exc)
        raise
