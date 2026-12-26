"""Dialogue Performance Interpretation Engine — converts raw script lines into acting directions."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class DialoguePerformance:
    speaker: str
    text: str
    emotion: str
    intensity: float
    delivery_style: str
    speaking_rate: float
    pitch_direction: str
    pause_before_sec: float
    pause_after_sec: float
    emphasis_words: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def interpret_dialogue_line(
    speaker: str,
    text: str,
    line_emotion: str = "neutral",
    character_state: dict[str, Any] | None = None,
) -> DialoguePerformance:
    """Derive expressive acting cues from line punctuation, emotion, and current character arc state."""
    low = text.lower()
    st_intensity = float((character_state or {}).get("emotional_intensity", 0.5))
    confidence = float((character_state or {}).get("confidence", 0.5))
    emotion = line_emotion or (character_state or {}).get("current_emotion", "neutral")

    # Determine delivery style, rate, pitch, and pauses
    if "!" in text and any(w in low for w in ("no", "stop", "get", "die", "kill", "betray", "shatter", "fight")):
        emotion = "anger" if confidence >= 0.45 else "fear"
        delivery, rate, pitch = "shouting", 1.15, "rising"
        p_before, p_after = 0.12, 0.35
        intensity = max(0.85, st_intensity)
    elif "!" in text:
        delivery, rate, pitch = "urgent", 1.10, "rising"
        p_before, p_after = 0.15, 0.30
        intensity = max(0.75, st_intensity)
    elif any(w in low for w in ("sorry", "goodbye", "forgive", "tears", "alone", "lost")):
        emotion = "sad"
        delivery, rate, pitch = "soft_somber", 0.88, "falling"
        p_before, p_after = 0.35, 0.55
        intensity = max(0.65, st_intensity)
    elif "?" in text and any(w in low for w in ("who", "what", "why", "secret", "trap", "now")):
        emotion = "suspense"
        delivery, rate, pitch = "tense_whisper", 0.94, "rising"
        p_before, p_after = 0.25, 0.40
        intensity = max(0.60, st_intensity)
    elif "..." in text:
        delivery, rate, pitch = "hesitant", 0.86, "flat_low"
        p_before, p_after = 0.30, 0.45
        intensity = max(0.55, st_intensity)
    else:
        delivery, rate, pitch = "natural", 1.0, "neutral"
        p_before, p_after = 0.15, 0.25
        intensity = round(min(1.0, max(0.35, st_intensity)), 2)

    # Highlight key emphasis words (long content words or shouted words)
    emphasis = [
        w.strip(".,!?;:\"'")
        for w in text.split()
        if len(w.strip(".,!?;:\"'")) >= 6 or w.isupper() and len(w) >= 2
    ][:3]

    return DialoguePerformance(
        speaker=speaker,
        text=text,
        emotion=emotion,
        intensity=round(min(1.0, intensity), 2),
        delivery_style=delivery,
        speaking_rate=round(rate, 2),
        pitch_direction=pitch,
        pause_before_sec=p_before,
        pause_after_sec=p_after,
        emphasis_words=emphasis,
    )
