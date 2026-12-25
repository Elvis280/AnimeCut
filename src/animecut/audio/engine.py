"""Local offline audio/TTS engine (Piper -> Windows offline SAPI -> cached silent fallback)."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np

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


def _synthesize_sapi(text: str, out_wav: Path, voice_idx: int = 0, rate: int = 0) -> bool:
    """Offline Windows System.Speech.Synthesis TTS (100% local, zero network)."""
    safe_text = text.replace("'", "''").replace('"', " ")
    safe_out = str(out_wav).replace("'", "''")
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$voices = $s.GetInstalledVoices() | Where-Object { $_.Enabled }; "
        f"if ($voices.Count -gt 0) {{ $s.SelectVoice($voices[{voice_idx} % $voices.Count].VoiceInfo.Name) }}; "
        f"$s.Rate = {int(rate)}; "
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


def _synthesize_piper(text: str, out_wav: Path, piper_bin: str, model_path: Path) -> bool:
    if not shutil.which(piper_bin) or not model_path.exists():
        return False
    try:
        r = subprocess.run(
            [piper_bin, "--model", str(model_path), "--output_file", str(out_wav)],
            input=text.encode("utf-8"),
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
) -> tuple[Path, float]:
    """Generate (or reuse cached) voiceover WAV for a shot. Returns (path, duration_sec)."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if out_wav.exists() and out_wav.stat().st_size > 1000:
        dur = probe_media(out_wav)["duration"]
        return out_wav, max(float(shot.get("duration_sec", 2.0)), dur)

    text = (shot.get("dialogue_text") or "").strip()
    if not text:
        dur = float(shot.get("duration_sec", 2.5))
        _write_silence(out_wav, dur)
        return out_wav, dur

    # Map character to consistent local voice index
    char_map = {c["name"]: c for c in characters}
    spk = shot.get("dialogue_speaker")
    voice_id = char_map.get(spk, {}).get("voice_id", "voice_0") if spk else "voice_0"
    try:
        voice_idx = int(str(voice_id).split("_")[-1])
    except Exception:
        voice_idx = 0

    cfg = tts_cfg or {}
    backend = cfg.get("default_backend", "auto")
    ok = False

    if backend in ("auto", "piper"):
        p_cfg = cfg.get("piper", {})
        models_dir = Path(p_cfg.get("models_dir", "models/piper"))
        onnx_files = sorted(models_dir.glob("*.onnx")) if models_dir.exists() else []
        if onnx_files:
            chosen = onnx_files[voice_idx % len(onnx_files)]
            ok = _synthesize_piper(text, out_wav, p_cfg.get("binary", "piper"), chosen)

    if not ok and backend in ("auto", "sapi"):
        rate = int(cfg.get("sapi", {}).get("rate", 0))
        ok = _synthesize_sapi(text, out_wav, voice_idx=voice_idx, rate=rate)

    if not ok:
        dur = float(shot.get("duration_sec", 2.8))
        _write_silence(out_wav, dur)
        return out_wav, dur

    actual_dur = probe_media(out_wav)["duration"]
    return out_wav, round(max(float(shot.get("duration_sec", 1.8)), actual_dur + 0.25), 2)
