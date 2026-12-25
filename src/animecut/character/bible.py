"""Persistent Character Bible: canonical identities, immutable/variable separation, and style-specific refs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from animecut.templates.registry import hex_to_rgb, load_template


def _char_color_signature(char_id: str) -> tuple[int, int, int]:
    """Deterministic vivid accent color derived from char_id so identity stays recognizable across styles."""
    digest = hashlib.sha256(char_id.encode("utf-8")).digest()
    r = 80 + (digest[0] % 165)
    g = 80 + (digest[1] % 165)
    b = 80 + (digest[2] % 165)
    return (r, g, b)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _draw_stylized_portrait(
    char: dict[str, Any],
    size: tuple[int, int],
    view: str,
    template: dict[str, Any] | None = None,
) -> Image.Image:
    """Create a clean, deterministic canonical or style-specific character reference sheet asset."""
    w, h = size
    sig = _char_color_signature(char["char_id"])
    if template:
        bg_hex = template["palette"]["background"][0]
        ink_hex = template["palette"]["ink"]
        acc_hex = template["palette"]["primary"][0]
        bg = hex_to_rgb(bg_hex)
        ink = hex_to_rgb(ink_hex)
        accent = hex_to_rgb(acc_hex)
    else:
        bg = (24, 28, 40)
        ink = (10, 12, 18)
        accent = sig

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Graphic backdrop motif
    draw.ellipse([w // 2 - int(w * 0.42), h // 2 - int(w * 0.42), w // 2 + int(w * 0.42), h // 2 + int(w * 0.42)],
                 fill=tuple(min(255, int(c * 1.18 + 12)) for c in bg))

    cx, cy = w // 2, int(h * 0.40)
    head_r = int(min(w, h) * 0.16)

    # Shoulders / torso silhouette (consistent proportions)
    shoulder_w = int(head_r * 2.1)
    draw.polygon(
        [
            (cx - shoulder_w, h),
            (cx - int(shoulder_w * 0.72), cy + int(head_r * 1.15)),
            (cx + int(shoulder_w * 0.72), cy + int(head_r * 1.15)),
            (cx + shoulder_w, h),
        ],
        fill=sig,
        outline=ink,
    )
    # Collar / accent badge
    draw.polygon(
        [(cx - int(head_r * 0.45), cy + int(head_r * 1.12)), (cx, cy + int(head_r * 1.95)), (cx + int(head_r * 0.45), cy + int(head_r * 1.12))],
        fill=accent,
        outline=ink,
    )

    # Head shape adjusted by view (front / side / three_quarter)
    offset_x = 0 if view == "front" else (-int(head_r * 0.22) if view == "side" else int(head_r * 0.12))
    draw.ellipse([cx - head_r, cy - head_r, cx + head_r, cy + head_r], fill=(238, 218, 200), outline=ink, width=4)

    # Hair silhouette (immutable identity block)
    draw.pieslice(
        [cx - int(head_r * 1.15), cy - int(head_r * 1.25), cx + int(head_r * 1.15), cy + int(head_r * 0.55)],
        start=170, end=370, fill=tuple(max(0, c - 45) for c in sig), outline=ink, width=4
    )
    # Expressive anime eyes
    eye_y = cy + int(head_r * 0.05)
    eye_r = max(4, int(head_r * 0.13))
    if view == "side":
        draw.ellipse([cx + offset_x - eye_r, eye_y - eye_r, cx + offset_x + eye_r, eye_y + eye_r], fill=accent, outline=ink, width=2)
    else:
        for side in (-1, 1):
            ex = cx + offset_x + side * int(head_r * 0.38)
            draw.ellipse([ex - eye_r, eye_y - eye_r, ex + eye_r, eye_y + eye_r], fill=accent, outline=ink, width=2)
            draw.ellipse([ex - eye_r // 2, eye_y - eye_r // 2, ex + eye_r // 2, eye_y + eye_r // 2], fill=(255, 255, 255))

    # Label strip
    label = f"{char['name'].upper()} | {view.upper()}"
    if template:
        label += f" | {template['id'].upper()}"
    draw.rectangle([0, h - 54, w, h], fill=(12, 14, 20))
    draw.text((16, h - 38), label, font=_font(20), fill=(255, 255, 255))
    return img


def generate_character_references(
    project_dir: Path,
    characters: list[dict[str, Any]],
    template_ids: list[str],
) -> list[dict[str, Any]]:
    """Create persistent canonical and style-specific reference folders for every character."""
    chars_root = project_dir / "characters"
    chars_root.mkdir(parents=True, exist_ok=True)
    updated: list[dict[str, Any]] = []

    for ch in characters:
        cid = ch["char_id"]
        cdir = chars_root / cid
        canon_dir = cdir / "canonical"
        canon_dir.mkdir(parents=True, exist_ok=True)

        # Save immutable identity JSON
        identity_path = cdir / "identity.json"
        identity_data = {
            "char_id": cid,
            "name": ch["name"],
            "immutable": {
                "age_appearance": ch.get("age_appearance"),
                "facial_structure": ch.get("facial_structure"),
                "hair_style": ch.get("hair_style"),
                "hair_color": ch.get("hair_color"),
                "eye_features": ch.get("eye_features"),
                "body_proportions": ch.get("body_proportions"),
                "distinctive_marks": ch.get("distinctive_marks", []),
                "identity_color_rgb": list(_char_color_signature(cid)),
            },
            "variable_defaults": {
                "clothing_default": ch.get("clothing_default"),
                "accessories": ch.get("accessories", []),
                "personality": ch.get("personality"),
                "voice_id": ch.get("voice_id", "voice_0"),
            },
            "relationships": ch.get("relationships", {}),
        }
        identity_path.write_text(json.dumps(identity_data, indent=2), encoding="utf-8")

        # Canonical views
        canon_refs = {}
        for view in ("front", "side", "three_quarter"):
            out = canon_dir / f"{view}.png"
            if not out.exists():
                _draw_stylized_portrait(ch, (512, 640), view, template=None).save(out)
            canon_refs[view] = str(out)

        # Combined character sheet
        sheet_out = canon_dir / "character_sheet.png"
        if not sheet_out.exists():
            sheet = Image.new("RGB", (512 * 3, 640), (16, 18, 26))
            for i, view in enumerate(("front", "side", "three_quarter")):
                sheet.paste(Image.open(canon_refs[view]), (i * 512, 0))
            sheet.save(sheet_out)
        canon_refs["character_sheet"] = str(sheet_out)
        ch["canonical_refs"] = canon_refs

        # Style-specific derived reference sets
        style_refs = ch.get("style_refs", {})
        for tid in template_ids:
            tpl = load_template(tid)
            sdir = cdir / "styles" / tid
            sdir.mkdir(parents=True, exist_ok=True)
            out = sdir / "front.png"
            if not out.exists():
                _draw_stylized_portrait(ch, (512, 640), "front", template=tpl).save(out)
            style_refs[tid] = {"front": str(out)}
        ch["style_refs"] = style_refs
        ch["approved"] = True
        updated.append(ch)

    return updated
