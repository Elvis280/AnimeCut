"""Reusable YAML Art Template Registry (single-style & multi-style modes)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from animecut.core.config import TEMPLATES_DIR


def list_templates(templates_dir: Path = TEMPLATES_DIR) -> list[str]:
    if not templates_dir.exists():
        return []
    return sorted([d.name for d in templates_dir.iterdir() if d.is_dir() and (d / "style.yaml").exists()])


def load_template(template_id: str, templates_dir: Path = TEMPLATES_DIR) -> dict[str, Any]:
    path = templates_dir / template_id / "style.yaml"
    if not path.exists():
        available = list_templates(templates_dir)
        raise FileNotFoundError(f"Template '{template_id}' not found. Available: {available}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    required = ("id", "name", "palette", "prompt_modifiers", "camera_preferences", "transition_preferences")
    for key in required:
        if key not in data:
            raise ValueError(f"Template '{template_id}' missing required key '{key}'")
    return data


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def compose_prompt(
    template: dict[str, Any], base_scene_prompt: str, identity_prompt: str = "", max_words: int = 62
) -> tuple[str, str]:
    """Combine template modifiers, immutable character identity, and scene description within CLIP's ~77-token budget."""
    mods = template.get("prompt_modifiers", {})
    parts = [identity_prompt, base_scene_prompt, mods.get("positive", "")]
    joined = ", ".join(p.strip() for p in parts if p and p.strip())
    words = joined.split()
    if len(words) > max_words:
        joined = " ".join(words[:max_words]).rstrip(",;")
    negative = str(mods.get("negative", "")).strip()
    return joined, negative
