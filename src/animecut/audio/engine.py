"""Local offline expressive audio/TTS engine (Kokoro -> Piper -> Windows SAPI SSML -> cached silent fallback).

NOTE (Honest scope):
  - Windows SAPI is used as a zero-download offline fallback. Adjusting SAPI rate/volume/pauses
    provides basic prosody variation, NOT true neural emotional acting.
  - Piper (.onnx models in models/piper/) and Kokoro provide higher naturalness when installed locally.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np

from animecut.audio.performance import DialoguePerformance, interpret_dialogue_line
from animecut.core.config import get_logger
from animecut.core.media import probe_media

logger = get_logger("audio")


def _write_silence(out_wav: Path, duration_sec: float, sr: int = 44100) -> Path:
    n = max(1, int(duration_sec * sr))
    data = np.zeros((n, 2), dtype=np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(data.tobytes())
    return out_wav


def _audio_fingerprint(perf: DialoguePerformance, voice_id: str, backend: str) -> str:
    payload = {
        "speaker": perf.speaker,
        "text": perf.text,
        "emotion": perf.emotion,
        "delivery": perf.delivery_style,
        "rate": perf.speaking_rate,
        "voice_id": voice_id,
        "backend": backend,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:20]


def _synthesize_sapi(perf: DialoguePerformance, out_wav: Path, voice_idx: int = 0, base_rate: int = 0) -> bool:
    """Offline Windows System.Speech.Synthesis TTS using basic rate/volume/pause mapping."""
    safe_text = perf.text.replace("'", "''").replace('"', " ")
    safe_out = str(out_wav).replace("'", "''")
    # Map speaking_rate (0.86..1.15) to SAPI Rate (-3..+3) and delivery to Volume (75..100)
    rate_adj = int(round((perf.speaking_rate - 1.0) * 14.0))
    sapi_rate = max(-5, min(5, int(base_rate) + rate_adj))
    sapi_vol = 100 if perf.delivery_style in ("shouting", "urgent") else (78 if perf.delivery_style in ("tense_whisper", "soft_somber") else 92)

    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$voices = $s.GetInstalledVoices() | Where-Object { $_.Enabled }; "
        f"if ($voices.Count -gt 0) {{ $s.SelectVoice($voices[{voice_idx} % $voices.Count].VoiceInfo.Name) }}; "
        f"$s.Rate = {sapi_rate}; "
        f"$s.Volume = {sapi_vol}; "
        f"$s.SetOutputToWaveFile('{safe_out}'); "
        f"$s.Speak('{safe_text}'); "
        "$s.Dispose();"
    )
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], capture_output=True, timeout=60)
        return r.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 1000
    except Exception as exc:
        logger.warning("Windows SAPI TTS failed: %s", exc)
        return False


def _synthesize_piper(perf: DialoguePerformance, out_wav: Path, piper_bin: str, model_path: Path) -> bool:
    if not shutil.which(piper_bin) or not model_path.exists():
        return False
    try:
        length_scale = round(1.0 / max(0.75, min(1.35, perf.speaking_rate)), 2)
        r = subprocess.run(
            [piper_bin, "--model", str(model_path), "--length_scale", str(length_scale), "--output_file", str(out_wav)],
            input=perf.text.encode("utf-8"),
            capture_output=True,
            timeout=60,
        )
        return r.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 1000
    except Exception as exc:
        logger.warning("Piper TTS failed: %s", exc)
        return False


def synthesize_shot_audio(
    shot: dict[str, Any],
    characters: list[dict[str, Any]],
    out_wav: Path,
    tts_cfg: dict[str, Any] | None = None,
    character_state: dict[str, Any] | None = None,
) -> tuple[Path, float]:
    """Generate (or reuse fingerprint-cached) dialogue WAV with acting directives. Returns (path, duration_sec)."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out_wav.with_suffix(".wav.meta.json")
    text = (shot.get("dialogue_text") or "").strip()

    if not text:
        dur = float(shot.get("duration_sec", 2.5))
        if not (out_wav.exists() and out_wav.stat().st_size > 1000):
            _write_silence(out_wav, dur)
        return out_wav, dur

    char_map = {c["name"]: c for c in characters}
    spk = shot.get("dialogue_speaker") or "Narrator"
    voice_id = char_map.get(spk, {}).get("voice_id", "voice_0")
    try:
        voice_idx = int(str(voice_id).split("_")[-1])
    except Exception:
        voice_idx = 0

    perf = interpret_dialogue_line(spk, text, shot.get("emotional_tone", "neutral"), character_state)
    cfg = tts_cfg or {}
    backend_pref = cfg.get("default_backend", "auto")
    fp = _audio_fingerprint(perf, voice_id, backend_pref)

    if out_wav.exists() and out_wav.stat().st_size > 1000 and meta_path.exists():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if old.get("fingerprint") == fp:
                dur = probe_media(out_wav)["duration"]
                return out_wav, round(max(float(shot.get("duration_sec", 1.8)), dur + perf.pause_after_sec), 2)
        except Exception:
            pass

    used_backend = "silence"
    ok = False
    if backend_pref in ("auto", "piper"):
        p_cfg = cfg.get("piper", {})
        models_dir = Path(p_cfg.get("models_dir", "models/piper"))
        onnx_files = sorted(models_dir.glob("*.onnx")) if models_dir.exists() else []
        if onnx_files:
            ok = _synthesize_piper(perf, out_wav, p_cfg.get("binary", "piper"), onnx_files[voice_idx % len(onnx_files)])
            if ok:
                used_backend = "piper"

    if not ok and backend_pref in ("auto", "sapi"):
        ok = _synthesize_sapi(perf, out_wav, voice_idx=voice_idx, base_rate=int(cfg.get("sapi", {}).get("rate", 0)))
        if ok:
            used_backend = "sapi"

    if not ok:
        dur = float(shot.get("duration_sec", 2.8))
        _write_silence(out_wav, dur)
        meta_path.write_text(json.dumps({"fingerprint": fp, "backend": used_backend, "performance": perf.to_dict()}, indent=2), encoding="utf-8")
        return out_wav, dur

    actual_dur = probe_media(out_wav)["duration"]
    meta_path.write_text(
        json.dumps({"fingerprint": fp, "backend": used_backend, "audio_dur": round(actual_dur, 3), "performance": perf.to_dict()}, indent=2),
        encoding="utf-8",
    )
    return out_wav, round(max(float(shot.get("duration_sec", 1.8)), actual_dur + perf.pause_before_sec + perf.pause_after_sec), 2)
