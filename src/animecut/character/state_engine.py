"""Persistent Character Arc & State Engine — tracks chronological emotional/physical changes without mutating identity."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CharacterState:
    char_id: str
    name: str
    scene_id: str
    scene_order: int
    emotional_baseline: str = "neutral"
    current_emotion: str = "neutral"
    emotional_intensity: float = 0.4
    confidence: float = 0.5
    development_stage: str = "introduction"
    clothing_condition: str = "clean"
    injuries: list[str] = field(default_factory=list)
    important_decisions: list[str] = field(default_factory=list)
    visual_state_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return round(max(lo, min(hi, v)), 2)


def _infer_stage(purpose: str, idx: int, total: int) -> str:
    p = (purpose or "").lower()
    if p == "flashback":
        return "flashback"
    if p == "climax":
        return "climax_resolve"
    if p == "resolution" or idx == total - 1:
        return "resolved"
    if p == "confrontation":
        return "turning_point"
    if idx == 0 or p == "setup":
        return "introduction"
    return "challenged"


def track_character_arcs(
    scenes: list[dict[str, Any]],
    characters: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Build chronological state timeline per character: returns {char_name: [state_per_scene, ...]}."""
    total = max(1, len(scenes))
    timelines: dict[str, list[dict[str, Any]]] = {}
    running: dict[str, CharacterState] = {}

    for ch in characters:
        running[ch["name"]] = CharacterState(
            char_id=ch["char_id"],
            name=ch["name"],
            scene_id="init",
            scene_order=-1,
            emotional_baseline=ch.get("personality", "neutral"),
            current_emotion="neutral",
            emotional_intensity=0.35,
            confidence=0.45,
            development_stage="introduction",
        )
        timelines[ch["name"]] = []

    for idx, sc in enumerate(scenes):
        low = (sc.get("raw_text") or "").lower()
        tone = sc.get("emotional_tone", "neutral")
        intensity = min(1.0, max(0.2, float(sc.get("intensity_score", 3.0)) / 8.0))
        purpose = sc.get("narrative_purpose", "progression")
        stage = _infer_stage(purpose, idx, total)

        for nm in sc.get("characters", []):
            if nm not in running:
                continue
            prev = running[nm]
            injuries = list(prev.injuries)
            condition = prev.clothing_condition
            decisions = list(prev.important_decisions)

            # Story-driven physical state changes (variable only — never touches immutable identity)
            if any(w in low for w in ("rain", "storm", "wet", "soaked")):
                condition = "rain-soaked"
            if any(w in low for w in ("battle", "clash", "explode", "shatter", "slash", "dust", "ash")):
                condition = "battle-damaged" if sc.get("is_action") else "dusty"
            if any(w in low for w in ("bleed", "blood", "wound", "injured", "hurt")) and "minor battle injury" not in injuries:
                injuries.append("minor battle injury")

            # Confidence shifts across narrative arc
            conf_delta = 0.0
            if tone in ("fearful", "suspense"):
                conf_delta = -0.08
            elif tone in ("action", "intense") or stage == "climax_resolve":
                conf_delta = +0.15
            elif stage == "resolved":
                conf_delta = +0.20
            elif tone == "emotional":
                conf_delta = +0.05

            # Extract decisive lines spoken by this character
            for dl in sc.get("dialogue", []):
                if dl.get("speaker") == nm and ("!" in dl.get("text", "") or any(w in dl.get("text", "").lower() for w in ("will", "must", "promise", "never"))):
                    dec = dl["text"][:80]
                    if dec not in decisions:
                        decisions.append(dec)

            notes = []
            if condition != "clean":
                notes.append(condition)
            if injuries:
                notes.append(", ".join(injuries))
            if stage == "climax_resolve":
                notes.append("determined posture")

            st = CharacterState(
                char_id=prev.char_id,
                name=nm,
                scene_id=sc["scene_id"],
                scene_order=idx,
                emotional_baseline=prev.emotional_baseline,
                current_emotion=tone,
                emotional_intensity=round(intensity, 2),
                confidence=_clamp(prev.confidence + conf_delta),
                development_stage=stage,
                clothing_condition=condition,
                injuries=injuries,
                important_decisions=decisions[-5:],
                visual_state_note="; ".join(notes),
            )
            running[nm] = st
            timelines[nm].append(st.to_dict())

    return timelines


def get_character_state_for_scene(
    timelines: dict[str, list[dict[str, Any]]], char_name: str, scene_id: str
) -> dict[str, Any] | None:
    for st in timelines.get(char_name, []):
        if st["scene_id"] == scene_id:
            return st
    return None


def save_character_states(project_dir: Path, timelines: dict[str, list[dict[str, Any]]]) -> Path:
    out = project_dir / "character_states.json"
    out.write_text(json.dumps(timelines, indent=2), encoding="utf-8")
    return out
