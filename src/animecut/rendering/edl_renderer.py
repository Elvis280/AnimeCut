"""Deterministic EDL Builder & FFmpeg Final Video Renderer."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from animecut.core.media import ffmpeg_bin
from animecut.core.models import EDL, EDLSegment


def build_edl(
    project_id: str,
    template_id: str,
    style_mode: str,
    shots: list[dict[str, Any]],
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    music_path: str | None = None,
) -> EDL:
    segments: list[EDLSegment] = []
    cursor = 0.0
    for s in sorted(shots, key=lambda x: x["order_index"]):
        dur = float(s.get("duration_sec", 3.0))
        segments.append(
            EDLSegment(
                order_index=s["order_index"],
                shot_id=s["shot_id"],
                scene_id=s["scene_id"],
                clip_path=s["clip_path"],
                audio_path=s.get("audio_path"),
                start_sec=round(cursor, 3),
                duration_sec=round(dur, 3),
                transition=s.get("transition", "crossfade"),
                caption_speaker=s.get("dialogue_speaker"),
                caption_text=s.get("dialogue_text"),
                is_cold_open=bool(s.get("is_cold_open", False)),
            )
        )
        cursor += dur
    return EDL(
        project_id=project_id,
        template_id=template_id,
        style_mode=style_mode,
        width=width,
        height=height,
        fps=fps,
        total_duration_sec=round(cursor, 3),
        segments=segments,
        music_path=music_path,
    )


def render_edl(edl: EDL, out_mp4: Path, edl_json_path: Path | None = None, target_lufs: float = -14.0) -> Path:
    """Concatenate animated clips + synchronized voiceovers (+ optional music) into final MP4."""
    if not edl.segments:
        raise ValueError("EDL has no segments to render.")
    if edl_json_path:
        edl_json_path.parent.mkdir(parents=True, exist_ok=True)
        edl_json_path.write_text(json.dumps(edl.to_dict(), indent=2), encoding="utf-8")

    ff = ffmpeg_bin()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="animecut_mux_") as td:
        tmp = Path(td)
        muxed_parts: list[Path] = []

        for idx, seg in enumerate(edl.segments):
            part_out = tmp / f"part_{idx:04d}.mp4"
            if seg.audio_path and Path(seg.audio_path).exists():
                cmd = [
                    ff, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", seg.clip_path, "-i", seg.audio_path,
                    "-c:v", "copy", "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "160k",
                    "-af", "apad", "-shortest", str(part_out),
                ]
            else:
                cmd = [
                    ff, "-y", "-hide_banner", "-loglevel", "error",
                    "-i", seg.clip_path, "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", str(part_out),
                ]
            subprocess.run(cmd, check=True)
            muxed_parts.append(part_out)

        concat_txt = tmp / "concat.txt"
        concat_txt.write_text(
            "\n".join(f"file '{str(p).replace(chr(39), '')}'" for p in muxed_parts),
            encoding="utf-8",
        )
        concat_mp4 = tmp / "concat.mp4"
        subprocess.run(
            [ff, "-y", "-hide_banner", "-loglevel", "error",
             "-f", "concat", "-safe", "0", "-i", str(concat_txt),
             "-c", "copy", str(concat_mp4)],
            check=True,
        )

        # Optional background music bed + loudness normalization
        if edl.music_path and Path(edl.music_path).exists():
            filt = (
                f"[1:a]aloop=loop=-1:size=2e+09,volume=0.14[bg];"
                f"[0:a][bg]amix=inputs=2:duration=first:dropout_transition=0,"
                f"loudnorm=I={target_lufs}:TP=-1.0:LRA=11[aout]"
            )
            subprocess.run(
                [ff, "-y", "-hide_banner", "-loglevel", "error",
                 "-i", str(concat_mp4), "-i", edl.music_path,
                 "-filter_complex", filt, "-map", "0:v", "-map", "[aout]",
                 "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                 "-movflags", "+faststart", str(out_mp4)],
                check=True,
            )
        else:
            subprocess.run(
                [ff, "-y", "-hide_banner", "-loglevel", "error",
                 "-i", str(concat_mp4),
                 "-af", f"loudnorm=I={target_lufs}:TP=-1.0:LRA=11",
                 "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                 "-movflags", "+faststart", str(out_mp4)],
                check=True,
            )
    return out_mp4
