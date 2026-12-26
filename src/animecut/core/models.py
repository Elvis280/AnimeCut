"""Typed data models for AnimeCut's script -> character -> storyboard -> EDL pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class DialogueLine:
    speaker: str
    text: str
    emotion: str = "neutral"
    line_index: int = 0


@dataclass
class SceneNode:
    scene_id: str
    order_index: int
    title: str
    location: str
    time_of_day: str
    raw_text: str
    narrative_purpose: str = "progression"
    emotional_tone: str = "neutral"
    intensity_score: float = 0.0
    is_action: bool = False
    is_climax: bool = False
    is_flashback: bool = False
    chronological_order: int = 0
    characters: list[str] = field(default_factory=list)
    dialogue: list[DialogueLine] = field(default_factory=list)
    style_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CharacterProfile:
    char_id: str
    name: str
    aliases: list[str] = field(default_factory=list)
    age_appearance: str = "young adult"
    facial_structure: str = "defined expressive features"
    hair_style: str = "distinct layered silhouette"
    hair_color: str = "dark"
    eye_features: str = "sharp expressive eyes"
    skin_tone: str = "unspecified"
    body_proportions: str = "balanced athletic build"
    distinctive_marks: list[str] = field(default_factory=list)
    clothing_default: str = "signature layered outfit"
    accessories: list[str] = field(default_factory=list)
    personality: str = "determined"
    motivations: str = "unspecified"
    fears: str = "unspecified"
    relationships: dict[str, str] = field(default_factory=dict)
    inferred_fields: list[str] = field(default_factory=list)
    voice_id: str = "voice_0"
    canonical_refs: dict[str, str] = field(default_factory=dict)
    style_refs: dict[str, dict[str, str]] = field(default_factory=dict)
    approved: bool = False

    def immutable_identity_prompt(self) -> str:
        marks = ", ".join(self.distinctive_marks) if self.distinctive_marks else "no distinctive scars"
        skin = f"{self.skin_tone} skin, " if self.skin_tone and self.skin_tone != "unspecified" else ""
        return (
            f"{self.name}, {self.age_appearance}, {skin}{self.facial_structure}, "
            f"{self.hair_color} {self.hair_style}, {self.eye_features}, "
            f"{self.body_proportions}, {marks}"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StoryboardShot:
    shot_id: str
    scene_id: str
    order_index: int
    shot_type: str
    camera_angle: str
    camera_movement: str
    location: str
    characters: list[str]
    character_ids: list[str]
    pose: str
    emotional_tone: str
    visual_description: str
    facial_expression: str = "neutral"
    environment: str = ""
    foreground: str = ""
    background: str = ""
    lighting: str = "cinematic natural light"
    focal_point: str = "subject"
    composition: str = "rule of thirds"
    dialogue_speaker: str | None = None
    dialogue_text: str | None = None
    duration_sec: float = 3.0
    style_id: str = "anime"
    transition: str = "crossfade"
    is_cold_open: bool = False
    reference_assets: list[str] = field(default_factory=list)
    image_path: str | None = None
    audio_path: str | None = None
    clip_path: str | None = None
    consistency_score: float | None = None
    generation_fingerprint: str | None = None
    validation_status: str = "pending"
    validation_notes: str = ""
    approved: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EDLSegment:
    order_index: int
    shot_id: str
    scene_id: str
    clip_path: str
    audio_path: str | None
    start_sec: float
    duration_sec: float
    transition: str
    caption_speaker: str | None = None
    caption_text: str | None = None
    is_cold_open: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EDL:
    project_id: str
    template_id: str
    style_mode: str
    width: int
    height: int
    fps: int
    total_duration_sec: float
    segments: list[EDLSegment] = field(default_factory=list)
    music_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
