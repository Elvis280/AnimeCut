"""Story-driven script analyzer: scene segmentation, character extraction, emotion, and cold-open selection."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from animecut.core.config import get_logger
from animecut.core.models import CharacterProfile, DialogueLine, SceneNode

logger = get_logger("script_analysis")

ACTION_WORDS = {
    "slash", "strike", "clash", "explode", "explosion", "run", "runs", "running",
    "leap", "jump", "punch", "kick", "sword", "blade", "blast", "shatter",
    "scream", "roar", "charge", "dodge", "blood", "fire", "lightning", "crash",
    "fight", "battle", "attack", "draw", "draws", "flash", "transform",
}
TENSE_WORDS = {
    "alone", "betray", "secret", "truth", "never", "die", "dead", "kill", "fear",
    "shadow", "dark", "whisper", "wait", "stop", "impossible", "promise", "lost",
    "broken", "cry", "tears", "shake", "tremble", "monster", "curse", "power",
    "danger", "warning", "trap", "last", "final", "goodbye", "shatter",
}
CALM_WORDS = {"morning", "breeze", "smile", "peace", "quiet", "warm", "soft", "gentle", "rest", "sky", "rain"}
FLASHBACK_WORDS = {"flashback", "years ago", "memory", "memories", "remembers", "earlier", "back then", "long ago", "childhood"}
STOP_SPEAKERS = {
    "INT", "EXT", "SCENE", "CUT", "FADE", "ACT", "THE", "AND", "BUT", "CHAPTER",
    "LOCATION", "TIME", "TITLE", "NARRATOR_NOTE", "TRANSITION", "NOTE",
}

HEADER_RE = re.compile(
    r"^(?:#{1,3}\s*(.+)|(?:SCENE\s+\d+\s*[:\-–]?\s*)(.*)|((?:INT|EXT|INT\./EXT)\.?\s+.+))$",
    re.IGNORECASE,
)
DIALOGUE_RE = re.compile(r"^([A-Z][A-Z0-9_ '\-]{1,28})\s*(?:\([^)]*\))?\s*:\s*(.+)$")


def _detect_emotion(text: str) -> str:
    low = text.lower()
    words = set(re.findall(r"[a-z]+", low))
    if "!" in text and (words & ACTION_WORDS):
        return "action"
    if words & {"cry", "tears", "sorry", "goodbye", "lost", "broken", "heart"}:
        return "emotional"
    if words & ACTION_WORDS:
        return "intense"
    if "?" in text or (words & TENSE_WORDS):
        return "suspense"
    if words & CALM_WORDS:
        return "calm"
    return "neutral"


def _score_intensity(text: str, dialogue: list[DialogueLine]) -> tuple[float, bool, str]:
    low = text.lower()
    words = re.findall(r"[a-z]+", low)
    wset = set(words)
    act_hits = len(wset & ACTION_WORDS)
    tense_hits = len(wset & TENSE_WORDS)
    excl = text.count("!")
    quest = text.count("?")
    score = min(10.0, act_hits * 1.4 + tense_hits * 1.1 + excl * 0.5 + quest * 0.35 + (0.6 if dialogue else 0.0))
    is_action = act_hits >= 2 or (act_hits >= 1 and excl >= 1)
    emotion = _detect_emotion(text)
    return round(score, 2), is_action, emotion


def _parse_header(line: str, idx: int) -> tuple[str, str, str]:
    m = HEADER_RE.match(line.strip())
    raw = (m.group(1) or m.group(2) or m.group(3) or f"Scene {idx + 1}").strip() if m else f"Scene {idx + 1}"
    tod = "DAY"
    if re.search(r"\bNIGHT\b", raw, re.I):
        tod = "NIGHT"
    elif re.search(r"\b(DUSK|EVENING|SUNSET)\b", raw, re.I):
        tod = "DUSK"
    elif re.search(r"\b(DAWN|MORNING)\b", raw, re.I):
        tod = "DAWN"
    loc = re.sub(r"^(INT\.|EXT\.|INT\./EXT\.)\s*", "", raw, flags=re.I)
    loc = re.sub(r"\s*[-–]\s*(DAY|NIGHT|DUSK|DAWN|MORNING|EVENING|SUNSET).*$", "", loc, flags=re.I).strip()
    return raw[:72], loc[:60] or "Unknown Location", tod


def parse_script_to_scenes(script_text: str) -> list[SceneNode]:
    """Deterministically segment TXT / Markdown / screenplay scripts without truncating content."""
    lines = [ln.rstrip() for ln in script_text.splitlines()]
    raw_blocks: list[tuple[str | None, list[str]]] = []
    cur_header: str | None = None
    cur_lines: list[str] = []

    has_explicit_headers = any(HEADER_RE.match(ln.strip()) for ln in lines if ln.strip())

    if has_explicit_headers:
        for ln in lines:
            st = ln.strip()
            if not st:
                continue
            if HEADER_RE.match(st):
                if cur_lines:
                    raw_blocks.append((cur_header, cur_lines))
                cur_header = st
                cur_lines = []
            else:
                cur_lines.append(st)
        if cur_lines:
            raw_blocks.append((cur_header, cur_lines))
    else:
        # Paragraph fallback for plain prose TXT scripts
        paras: list[str] = []
        buf: list[str] = []
        for ln in lines:
            if not ln.strip():
                if buf:
                    paras.append(" ".join(buf))
                    buf = []
            else:
                buf.append(ln.strip())
        if buf:
            paras.append(" ".join(buf))
        for i, p in enumerate(paras):
            raw_blocks.append((f"Scene {i + 1}", [p]))

    scenes: list[SceneNode] = []
    for idx, (hdr, body_lines) in enumerate(raw_blocks):
        title, location, tod = _parse_header(hdr or f"Scene {idx + 1}", idx)
        dialogue: list[DialogueLine] = []
        speakers: list[str] = []
        for li, ln in enumerate(body_lines):
            dm = DIALOGUE_RE.match(ln)
            if dm:
                spk = dm.group(1).strip().title()
                if dm.group(1).strip().upper() not in STOP_SPEAKERS:
                    txt = dm.group(2).strip().strip('"')
                    dialogue.append(DialogueLine(speaker=spk, text=txt, emotion=_detect_emotion(txt), line_index=li))
                    if spk not in speakers:
                        speakers.append(spk)

        joined = "\n".join(body_lines)
        score, is_action, emotion = _score_intensity(joined, dialogue)
        is_flashback = any(kw in f"{title} {joined}".lower() for kw in FLASHBACK_WORDS)
        scenes.append(
            SceneNode(
                scene_id=f"scene_{idx + 1:03d}",
                order_index=idx,
                title=title,
                location=location,
                time_of_day=tod,
                raw_text=joined,
                emotional_tone=emotion,
                intensity_score=score,
                is_action=is_action,
                is_flashback=is_flashback,
                chronological_order=-1 if is_flashback else idx,
                characters=speakers,
                dialogue=dialogue,
            )
        )

    # Assign narrative purpose & climax flag across the full story arc
    if scenes:
        max_idx = max(range(len(scenes)), key=lambda i: scenes[i].intensity_score)
        for i, sc in enumerate(scenes):
            if sc.is_flashback:
                sc.narrative_purpose = "flashback"
            elif i == 0:
                sc.narrative_purpose = "setup"
            elif i == len(scenes) - 1:
                sc.narrative_purpose = "resolution"
            elif i == max_idx:
                sc.narrative_purpose = "climax"
                sc.is_climax = True
            elif sc.is_action:
                sc.narrative_purpose = "confrontation"
            elif sc.intensity_score >= 4.0:
                sc.narrative_purpose = "rising_tension"
            else:
                sc.narrative_purpose = "progression"

    return scenes


def validate_script_coverage(script_text: str, scenes: list[SceneNode]) -> dict[str, Any]:
    """Verify every dialogue line from the original script is preserved in parsed scenes."""
    expected: list[str] = []
    for ln in script_text.splitlines():
        dm = DIALOGUE_RE.match(ln.strip())
        if dm and dm.group(1).strip().upper() not in STOP_SPEAKERS:
            expected.append(dm.group(2).strip().strip('"'))

    preserved = {dl.text.strip() for sc in scenes for dl in sc.dialogue}
    missing = [line for line in expected if line not in preserved]
    return {
        "ok": len(missing) == 0,
        "script_dialogue_count": len(expected),
        "preserved_count": len(expected) - len(missing),
        "missing_lines": missing,
    }


def extract_characters(scenes: list[SceneNode]) -> list[CharacterProfile]:
    """Build deterministic CharacterProfile entries from script speakers with consistent visual signatures."""
    seen_order: list[str] = []
    counts: dict[str, int] = {}
    for sc in scenes:
        for ch in sc.characters:
            if ch not in counts:
                seen_order.append(ch)
                counts[ch] = 0
            counts[ch] += 1

    hair_colors = ["midnight black", "silver white", "crimson red", "cobalt blue", "golden blonde", "emerald green"]
    hair_styles = ["spiky layered hair", "long flowing hair", "sharp swept-back hair", "textured bob cut", "tied ponytail"]
    outfits = ["dark armored coat", "tailored long jacket", "hooded traveler cloak", "ceremonial battle attire", "sleek tactical wear"]

    profiles: list[CharacterProfile] = []
    for i, name in enumerate(seen_order):
        char_id = f"char_{i + 1:03d}"
        rels = {other: "connected in story" for other in seen_order if other != name}
        profiles.append(
            CharacterProfile(
                char_id=char_id,
                name=name,
                hair_color=hair_colors[i % len(hair_colors)],
                hair_style=hair_styles[i % len(hair_styles)],
                clothing_default=outfits[i % len(outfits)],
                relationships=rels,
                voice_id=f"voice_{i % 4}",
            )
        )
    return profiles


def select_cold_open_scene(scenes: list[SceneNode]) -> SceneNode | None:
    """Select the strongest real, dramatic moment strictly from the supplied script (prefer non-opening scene)."""
    if not scenes:
        return None
    if len(scenes) == 1:
        return scenes[0]
    # Prefer climax or highest-intensity moment AFTER scene 0 so the teaser jumps into the story hook
    candidates = scenes[1:]
    best = max(
        candidates,
        key=lambda s: (
            s.intensity_score
            + (2.0 if s.is_climax else 0.0)
            + (1.2 if s.is_action else 0.0)
            + (0.8 if s.dialogue else 0.0)
        ),
    )
    return best


def enrich_with_ollama(
    scenes: list[SceneNode],
    model: str = "qwen2.5:7b",
    base_url: str = "http://localhost:11434",
    timeout_sec: float = 90.0,
) -> bool:
    """Optionally ask local Ollama to refine emotional_tone & narrative_purpose per scene (no truncation)."""
    try:
        httpx.get(f"{base_url}/api/tags", timeout=3.0).raise_for_status()
    except Exception:
        logger.info("Ollama offline — using deterministic script analysis.")
        return False

    updated = False
    for sc in scenes:
        prompt = (
            "Return ONLY JSON with keys 'emotional_tone' (one of: neutral, calm, suspense, intense, action, emotional) "
            "and 'narrative_purpose' (short phrase, max 5 words). Do NOT invent events.\n"
            f"Scene: {sc.title}\nText: {sc.raw_text[:800]}"
        )
        try:
            r = httpx.post(
                f"{base_url}/api/generate",
                json={"model": model, "prompt": prompt, "stream": False, "format": "json"},
                timeout=timeout_sec,
            )
            r.raise_for_status()
            data = json.loads(r.json().get("response", "{}"))
            if data.get("emotional_tone"):
                sc.emotional_tone = str(data["emotional_tone"]).lower()
            if data.get("narrative_purpose"):
                sc.narrative_purpose = str(data["narrative_purpose"])[:48]
            updated = True
        except Exception as exc:
            logger.warning("Ollama enrichment skipped for %s: %s", sc.scene_id, exc)
    return updated


def analyze_script(script_text: str, use_ollama: bool = False, model: str = "qwen2.5:7b") -> dict[str, Any]:
    scenes = parse_script_to_scenes(script_text)
    characters = extract_characters(scenes)
    cold_open = select_cold_open_scene(scenes)
    coverage = validate_script_coverage(script_text, scenes)
    llm_used = enrich_with_ollama(scenes, model=model) if use_ollama else False
    return {
        "scenes": scenes,
        "characters": characters,
        "cold_open_scene_id": cold_open.scene_id if cold_open else None,
        "coverage": coverage,
        "llm_enriched": llm_used,
    }
