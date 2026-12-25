"""Phase 2: Episode-Level automated reel planning & rendering from cached SQLite scenes."""

import json
import sys
from pathlib import Path
from typing import Any

from . import archive, db
from .config import get_logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import reel_engine as eng

logger = get_logger("planner")

CATEGORIES = {
    "dialogue_hook": {
        "beat_sec": 0.60,
        "act1_dur": 16.0,
        "n_drops": 10,
        "label": "DIALOGUE HOOK",
        "keywords": ("alone", "defeat", "impossible", "strong", "truth", "never", "promise", "why", "kill"),
    },
    "action_drop": {
        "beat_sec": 0.45,
        "act1_dur": 5.0,
        "n_drops": 12,
        "label": "ACTION DROP",
        "keywords": ("fight", "slash", "clash", "sword", "punch", "explosion", "blast", "attack", "battle", "spark"),
    },
    "climax_recap": {
        "beat_sec": 0.55,
        "act1_dur": 10.0,
        "n_drops": 10,
        "label": "CLIMAX EDIT",
        "keywords": ("final", "climax", "end", "destroy", "fire", "blood", "lightning", "power"),
    },
    "transformation": {
        "beat_sec": 0.50,
        "act1_dur": 8.0,
        "n_drops": 10,
        "label": "TRANSFORMATION",
        "keywords": ("transform", "aura", "glow", "awaken", "evolve", "power", "form", "energy", "eye", "eyes"),
    },
}


def _keyword_score(scene: dict[str, Any], keywords: tuple[str, ...]) -> float:
    text = f"{scene.get('description') or ''} {scene.get('transcript') or ''}".lower()
    if not text.strip() or not keywords:
        return 0.0
    hits = sum(1 for kw in keywords if kw in text)
    vision_bonus = 0.5 if scene.get("description_source") == "vision" else 0.0
    return hits * 1.5 + (vision_bonus if hits > 0 else 0.0)


def _op_ed_margins(episode_dur: float) -> tuple[float, float]:
    """Proportional OP/ED skip margins: never exclude scenes in short clips or OVAs."""
    if episode_dur < 600.0:
        margin = min(15.0, episode_dur * 0.05)
        return margin, max(margin + 1.0, episode_dur - margin)
    lead = min(90.0, episode_dur * 0.08)
    tail = min(95.0, episode_dur * 0.08)
    return lead, max(lead + 1.0, episode_dur - tail)


def _pick_best_dialogue_window(
    scenes: list[dict[str, Any]], target_dur: float, episode_dur: float, keywords: tuple[str, ...] = ()
) -> tuple[float, float]:
    """Find a dramatic dialogue/calm scene window using transcript/vision keywords + energy jump."""
    lo, hi = _op_ed_margins(episode_dur)
    best_score = -1.0
    best_start = max(0.0, episode_dur * 0.35)
    for i, s in enumerate(scenes):
        if s["start_sec"] < lo or s["start_sec"] > hi:
            continue
        if s["tag"] not in ("dialogue", "dialogue_intense", "calm"):
            continue
        future = scenes[i + 1: i + 4]
        future_peak = max((f["audio_rms"] for f in future), default=0.0)
        kw = _keyword_score(s, keywords)
        score = (future_peak - s["audio_rms"]) + (0.02 if s["duration_sec"] >= 3.0 else 0.0) + kw * 0.08
        if score > best_score:
            best_score = score
            best_start = s["start_sec"]
    start = round(max(0.0, min(episode_dur - target_dur - 1.0, best_start)), 2)
    return start, round(start + target_dur, 2)


def _pick_top_action_clips(
    scenes: list[dict[str, Any]], n_clips: int, episode_dur: float, keywords: tuple[str, ...] = ()
) -> list[dict[str, Any]]:
    """Select well-spaced clips fusing vision/transcript keywords, motion, audio RMS, and cut score."""
    lo, hi = _op_ed_margins(episode_dur)
    pool = [s for s in scenes if lo <= s["start_sec"] <= hi]
    if len(pool) < n_clips:
        pool = list(scenes)

    ranked = sorted(
        pool,
        key=lambda s: (
            _keyword_score(s, keywords),
            1.0 if s["tag"] in ("action", "climax") else 0.0,
            s.get("motion_score", 0.0),
            s["audio_rms"],
            s["cut_score"],
        ),
        reverse=True,
    )
    chosen: list[dict[str, Any]] = []
    for s in ranked:
        if all(abs(s["start_sec"] - c["src_start"]) >= 2.5 for c in chosen):
            chosen.append({"src_start": round(float(s["start_sec"]), 2), "bw": False})
        if len(chosen) >= n_clips:
            break

    # Apply manga B&W contrast flip rhythm on every 3rd beat cut (per style_sheet.md)
    for idx, item in enumerate(chosen):
        item["bw"] = (idx % 3 == 2)
    return chosen


def build_episode_plan(
    episode_id: int,
    category: str = "dialogue_hook",
    use_ollama: bool = False,
    model: str = "qwen2.5:7b",
) -> dict[str, Any]:
    """Generate a ready-to-render edit plan JSON from cached SQLite scenes."""
    if category not in CATEGORIES:
        raise ValueError(f"Unknown category '{category}'. Valid: {list(CATEGORIES)}")
    cfg = CATEGORIES[category]
    eps = [e for e in db.list_episodes() if e["id"] == episode_id]
    if not eps:
        raise ValueError(f"Episode #{episode_id} not found")
    ep = eps[0]
    scenes = db.get_scenes(episode_id)
    if not scenes:
        raise ValueError(f"Episode #{episode_id} has no analyzed scenes yet. Run 'analyze' first.")

    dur = float(ep["duration_sec"])
    kws = cfg.get("keywords", ())
    a1s, a1e = _pick_best_dialogue_window(scenes, cfg["act1_dur"], dur, keywords=kws)
    drops = _pick_top_action_clips(scenes, cfg["n_drops"], dur, keywords=kws)

    end_card = ep["anime_name"].upper()[:14] if ep["anime_name"] != "unsorted" else "ANIME EDIT"
    wm = ep["anime_name"].upper()[:18] if ep["anime_name"] != "unsorted" else "AMV ENGINE"

    # Build clean default captions matching the selected category
    if category == "action_drop":
        captions = [
            {"start": 0.2, "end": 2.4, "setup": "WAIT FOR THE", "hero": "DROP", "glow_rgb": [255, 190, 45], "rgb_split": True},
            {"start": 2.4, "end": 4.8, "setup": "NO MERCY",     "hero": "WATCH THIS", "glow_rgb": [255, 45, 75], "rgb_split": True},
        ]
    elif category == "climax_recap":
        captions = [
            {"start": 0.2, "end": 3.4, "setup": "EVERYTHING LED", "hero": "TO THIS", "glow_rgb": [255, 190, 45], "rgb_split": True},
            {"start": 3.4, "end": 6.8, "setup": "NO TURNING",     "hero": "BACK NOW", "glow_rgb": [50, 220, 255], "rgb_split": False},
            {"start": 6.8, "end": 9.8, "setup": "IT ENDS",        "hero": "HERE", "glow_rgb": [255, 45, 75], "rgb_split": True},
        ]
    else:
        captions = [
            {"start": 0.2, "end": 3.5, "setup": "NOBODY THOUGHT",   "hero": "IT WAS POSSIBLE", "glow_rgb": [255, 190, 45], "rgb_split": True},
            {"start": 3.8, "end": 7.5, "setup": "UNTIL HE",         "hero": "STEPPED UP",      "glow_rgb": [50, 220, 255], "rgb_split": False},
            {"start": 7.8, "end": 11.8,"setup": "AND FACED IT",     "hero": "ALONE",           "glow_rgb": [255, 190, 45], "rgb_split": True},
            {"start": 12.1,"end": 15.6,"setup": "NOW WATCH",        "hero": "HIM END IT",      "glow_rgb": [255, 45, 75],  "rgb_split": True},
        ]

    base_plan = {
        "schema_version": "1.0",
        "scope": "episode",
        "act1_start": a1s,
        "act1_end": a1e,
        "beat_sec": cfg["beat_sec"],
        "watermark": wm,
        "end_card": end_card,
        "end_card_sec": 1.3,
        "captions": captions,
        "drop_clips": drops,
    }

    if use_ollama:
        summary = "\n".join(
            f"  - {s['start_sec']:.1f}s-{s['end_sec']:.1f}s [{s['tag']}] rms={s['audio_rms']:.3f} luma={s['brightness']:.0f}"
            for s in sorted(scenes, key=lambda x: x["audio_rms"], reverse=True)[:18]
        )
        notes = f"Category: {category}. Prefer act1 around {a1s:.1f}s-{a1e:.1f}s and pick the punchiest {cfg['n_drops']} drop clips."
        try:
            llm_plan = eng.generate_edit_plan(
                model=model,
                user_notes=notes,
                video_dur=dur,
                peaks_summary=summary,
                transcript_text="",
                end_card=end_card,
                watermark=wm,
                beat_sec=cfg["beat_sec"],
            )
            return llm_plan
        except Exception as exc:
            logger.warning("Ollama plan failed (%s); falling back to cached heuristic plan.", exc)

    return eng.sanitize_plan(base_plan, dur, end_card, wm, cfg["beat_sec"])


def generate_episode_reels(
    episode_id: int,
    categories: list[str] | None = None,
    use_ollama: bool = False,
    model: str = "qwen2.5:7b",
    render: bool = False,
    width: int = 1080,
    height: int = 1920,
    fps: int = 60,
    music_path: str | None = None,
) -> list[dict[str, Any]]:
    """Build (and optionally render + verify) episode-level reels organized in export/<anime>/<ep>/<cat>/."""
    cats = categories or ["dialogue_hook", "action_drop"]
    eps = [e for e in db.list_episodes() if e["id"] == episode_id]
    if not eps:
        raise ValueError(f"Episode #{episode_id} not found")
    ep = eps[0]

    results = []
    for cat in cats:
        plan = build_episode_plan(episode_id, category=cat, use_ollama=use_ollama, model=model)
        out_path = archive.organized_export_path(
            anime_name=ep["anime_name"],
            episode_label=f"ep_{episode_id}",
            category=cat,
            filename=f"{cat}.mp4",
        )
        entry: dict[str, Any] = {"category": cat, "output_path": str(out_path), "rendered": False, "plan": plan}
        if render:
            src_video = db.resolve_episode_source(ep)
            logger.info("Rendering episode #%d [%s] -> %s", episode_id, cat, out_path)
            eng.render_reel(
                video_path=src_video,
                plan=plan,
                out_path=str(out_path),
                music_path=music_path,
                width=width,
                height=height,
                fps=fps,
                use_nvenc=True,
            )
            ok, rdur, rbytes, issues = archive.verify_reel(str(out_path))
            db.record_reel(
                scope="episode",
                anime_name=ep["anime_name"],
                episode_id=episode_id,
                category=cat,
                output_path=str(out_path),
                duration_sec=rdur,
                size_bytes=rbytes,
                plan_json=json.dumps(plan),
                verified=ok,
            )
            db.log_job("generate", "ok" if ok else "error", f"{cat} -> {out_path.name} verified={ok} issues={issues}", episode_id=episode_id)
            entry.update({"rendered": True, "verified": ok, "issues": issues, "duration_sec": round(rdur, 2), "size_mb": round(rbytes / 1e6, 2)})
        results.append(entry)
    return results
