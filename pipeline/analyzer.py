"""Automated episode analysis: scene boundaries, audio RMS, brightness, tagging, keyframe cache."""

import re
import subprocess
import tempfile
import wave
from pathlib import Path

import cv2
import numpy as np

from . import db
from .config import KEYFRAMES_DIR, get_logger

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import reel_engine as eng

logger = get_logger("analyzer")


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


def _sample_keyframe_and_brightness(cap: cv2.VideoCapture, t_sec: float, save_path: Path | None) -> float:
    cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
    ok, frame = cap.read()
    if not ok or frame is None:
        return 0.0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    if save_path is not None:
        h, w = frame.shape[:2]
        tw = 320
        th = max(1, int(h * (tw / max(1, w))))
        thumb = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(save_path), thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return brightness


def analyze_episode(episode_id: int, scene_threshold: float = 0.30, force: bool = False) -> dict:
    """Analyze a registered episode once and cache all scene metadata & keyframes in SQLite."""
    db.init_db()
    eps = [e for e in db.list_episodes() if e["id"] == episode_id]
    if not eps:
        raise ValueError(f"Episode #{episode_id} not found")
    ep = eps[0]

    if ep["status"] in ("analyzed", "archived") and not force:
        logger.info("Episode #%d already analyzed — skipping (use force=True to re-run).", episode_id)
        return {"episode_id": episode_id, "skipped": True, "scenes": len(db.get_scenes(episode_id))}

    video_path = ep["source_path"]
    if not Path(video_path).exists():
        msg = f"Source file missing: {video_path}"
        db.update_episode_status(episode_id, "error", error_message=msg)
        db.log_job("analyze", "error", msg, episode_id=episode_id)
        raise FileNotFoundError(msg)

    try:
        db.update_episode_status(episode_id, "analyzing")
        logger.info("Analyzing episode #%d: %s", episode_id, ep["episode_title"])

        dur = float(ep["duration_sec"])
        cuts = detect_scene_cuts(video_path, threshold=scene_threshold)
        rms_env, bin_sec = compute_audio_envelope(video_path) if ep["has_audio"] else (np.zeros(1), 0.5)

        # Build clean non-overlapping scenes (merge micro-cuts < 0.8s)
        boundaries: list[tuple[float, float]] = [(0.0, 0.0)]
        for ts, score in cuts:
            if ts - boundaries[-1][0] >= 0.8 and ts < dur - 0.5:
                boundaries.append((ts, score))
        boundaries.append((dur, 0.0))

        # Thresholds for simple heuristic tagging (upgraded later by vision/LLM)
        p75 = float(np.percentile(rms_env, 75)) if len(rms_env) > 0 else 0.1
        p35 = float(np.percentile(rms_env, 35)) if len(rms_env) > 0 else 0.03

        kf_dir = KEYFRAMES_DIR / f"ep_{episode_id}"
        kf_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(video_path)

        scenes = []
        # Save keyframes for up to 60 evenly distributed or high-energy scenes
        step_kf = max(1, (len(boundaries) - 1) // 60)

        for idx in range(len(boundaries) - 1):
            start_s, cut_score = boundaries[idx]
            end_s = boundaries[idx + 1][0]
            sdur = round(end_s - start_s, 3)

            b0 = max(0, min(len(rms_env) - 1, int(start_s / bin_sec)))
            b1 = max(b0 + 1, min(len(rms_env), int(end_s / bin_sec) + 1))
            avg_rms = float(np.mean(rms_env[b0:b1])) if len(rms_env) else 0.0

            if avg_rms >= p75 and sdur <= 4.5:
                tag = "action"
            elif avg_rms >= p75:
                tag = "climax"
            elif avg_rms <= p35 and sdur >= 3.0:
                tag = "calm"
            else:
                tag = "dialogue"

            mid_s = (start_s + end_s) * 0.5
            save_kf = (idx % step_kf == 0) or (tag in ("action", "climax") and idx % 2 == 0)
            kf_path = kf_dir / f"scene_{idx:04d}.jpg" if save_kf else None
            brightness = _sample_keyframe_and_brightness(cap, mid_s, kf_path)

            scenes.append({
                "scene_index": idx,
                "start_sec": round(start_s, 3),
                "end_sec": round(end_s, 3),
                "duration_sec": sdur,
                "audio_rms": round(avg_rms, 4),
                "brightness": round(brightness, 2),
                "cut_score": round(cut_score, 3),
                "tag": tag,
                "keyframe_path": str(kf_path) if kf_path and kf_path.exists() else None,
                "transcript": None,
                "description": f"{tag} scene ({sdur:.1f}s, rms={avg_rms:.3f}, luma={brightness:.0f})",
            })

        cap.release()
        db.replace_scenes(episode_id, scenes)
        db.update_episode_status(episode_id, "analyzed", analyzed=True)
        n_action = sum(1 for s in scenes if s["tag"] in ("action", "climax"))
        msg = f"Indexed {len(scenes)} scenes ({n_action} action/climax)"
        db.log_job("analyze", "ok", msg, episode_id=episode_id)
        logger.info("Episode #%d done: %s", episode_id, msg)
        return {"episode_id": episode_id, "skipped": False, "scenes": len(scenes), "action_scenes": n_action}
    except Exception as exc:
        db.update_episode_status(episode_id, "error", error_message=str(exc))
        db.log_job("analyze", "error", str(exc), episode_id=episode_id)
        logger.error("Failed analyzing episode #%d: %s", episode_id, exc)
        raise
