"""Persistent Character Bible: immutable/variable separation, SD 1.5 AI reference sheets, and explicit approval."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from animecut.core.config import get_logger
from animecut.core.media import load_font as _font
from animecut.templates.registry import hex_to_rgb, load_template

logger = get_logger("character_bible")


def _char_color_signature(char_id: str) -> tuple[int, int, int]:
    """Deterministic subtle identity signature color derived from char_id."""
    digest = hashlib.sha256(char_id.encode("utf-8")).digest()
    return (80 + (digest[0] % 165), 80 + (digest[1] % 165), 80 + (digest[2] % 165))


def _immutable_prompt(ch: dict[str, Any]) -> str:
    marks = ", ".join(ch.get("distinctive_marks") or []) or "no scars"
    skin = f"{ch['skin_tone']} skin, " if ch.get("skin_tone") and ch["skin_tone"] != "unspecified" else ""
    return (
        f"{ch['name']}, {ch.get('age_appearance', 'young adult')}, {skin}"
        f"{ch.get('facial_structure', 'defined features')}, "
        f"{ch.get('hair_color', 'dark')} {ch.get('hair_style', 'layered hair')}, "
        f"{ch.get('eye_features', 'expressive eyes')}, {ch.get('clothing_default', 'signature outfit')}, {marks}"
    )


def _draw_test_placeholder_portrait(
    char: dict[str, Any],
    size: tuple[int, int],
    view: str,
    template: dict[str, Any] | None = None,
) -> Image.Image:
    """Offline test/preview placeholder portrait ONLY. Production uses backend='diffusers'."""
    w, h = size
    sig = _char_color_signature(char["char_id"])
    if template:
        bg = hex_to_rgb(template["palette"]["background"][0])
        ink = hex_to_rgb(template["palette"]["ink"])
        accent = hex_to_rgb(template["palette"]["primary"][0])
    else:
        bg, ink, accent = (24, 28, 40), (10, 12, 18), sig

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    cx, cy, head_r = w // 2, int(h * 0.40), int(min(w, h) * 0.16)
    sw = int(head_r * 2.1)
    draw.polygon(
        [(cx - sw, h), (cx - int(sw * 0.72), cy + int(head_r * 1.15)), (cx + int(sw * 0.72), cy + int(head_r * 1.15)), (cx + sw, h)],
        fill=sig, outline=ink,
    )
    offset_x = 0 if view == "front" else (-int(head_r * 0.22) if view == "side" else int(head_r * 0.12))
    draw.ellipse([cx - head_r, cy - head_r, cx + head_r, cy + head_r], fill=(238, 218, 200), outline=ink, width=4)
    draw.pieslice(
        [cx - int(head_r * 1.15), cy - int(head_r * 1.25), cx + int(head_r * 1.15), cy + int(head_r * 0.55)],
        start=170, end=370, fill=tuple(max(0, c - 45) for c in sig), outline=ink, width=4,
    )
    ey, er = cy + int(head_r * 0.05), max(4, int(head_r * 0.13))
    if view == "side":
        draw.ellipse([cx + offset_x - er, ey - er, cx + offset_x + er, ey + er], fill=accent, outline=ink, width=2)
    else:
        for side in (-1, 1):
            ex = cx + offset_x + side * int(head_r * 0.38)
            draw.ellipse([ex - er, ey - er, ex + er, ey + er], fill=accent, outline=ink, width=2)
    label = f"{char['name'].upper()} | {view.upper()} (PLACEHOLDER)"
    draw.rectangle([0, h - 50, w, h], fill=(12, 14, 20))
    draw.text((14, h - 36), label, font=_font(18), fill=(255, 255, 255))
    return img


def _render_ref_with_sd15(
    char: dict[str, Any],
    view: str,
    out_path: Path,
    template: dict[str, Any] | None,
    diffusers_cfg: dict[str, Any],
    anchor_ref: Path | None = None,
) -> Path:
    """Generate a real AI character reference view using local SD 1.5 FP16."""
    from animecut.visual_generation.conditioning import (
        CLIPPromptBudgeter,
        generate_with_reference_conditioning,
    )
    from animecut.visual_generation.generator import _get_cached_sd15_pipes

    model_path = str(diffusers_cfg.get("model_path", "models/sd15_local"))
    t2i, i2i = _get_cached_sd15_pipes(model_path, diffusers_cfg)
    budgeter = CLIPPromptBudgeter(model_path)

    style_mods = template["prompt_modifiers"]["positive"] if template else "clean anime character design sheet, neutral studio background"
    neg = str(template["prompt_modifiers"]["negative"]) if template else "blurry, deformed, watermark, text, extra limbs"
    view_desc = {
        "front": "front view character reference portrait, neutral expression, centered bust, plain background",
        "side": "side profile view character reference portrait, neutral expression, plain background",
        "three_quarter": "three-quarter angle character reference portrait, subtle expression, plain background",
    }.get(view, f"{view} character reference portrait")

    prompt, _ = budgeter.budget(_immutable_prompt(char), view_desc, style_mods)
    seed = int.from_bytes(hashlib.sha256(f"{char['char_id']}:{view}".encode()).digest()[:4], "big")
    img, _, _ = generate_with_reference_conditioning(
        txt2img_pipe=t2i,
        img2img_pipe=i2i if anchor_ref else None,
        prompt=prompt,
        negative_prompt=neg,
        ref_image_path=str(anchor_ref) if anchor_ref else None,
        width=512,
        height=640,
        steps=int(diffusers_cfg.get("num_inference_steps", 20)),
        strength=0.58,
        seed=seed,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def write_identity_json(cdir: Path, ch: dict[str, Any]) -> Path:
    identity_path = cdir / "identity.json"
    identity_data = {
        "char_id": ch["char_id"],
        "name": ch["name"],
        "aliases": ch.get("aliases", []),
        "approved": bool(ch.get("approved", False)),
        "inferred_fields": ch.get("inferred_fields", []),
        "immutable": {
            "age_appearance": ch.get("age_appearance"),
            "facial_structure": ch.get("facial_structure"),
            "hair_style": ch.get("hair_style"),
            "hair_color": ch.get("hair_color"),
            "eye_features": ch.get("eye_features"),
            "skin_tone": ch.get("skin_tone"),
            "body_proportions": ch.get("body_proportions"),
            "distinctive_marks": ch.get("distinctive_marks", []),
        },
        "variable_defaults": {
            "clothing_default": ch.get("clothing_default"),
            "accessories": ch.get("accessories", []),
            "personality": ch.get("personality"),
            "motivations": ch.get("motivations", "unspecified"),
            "fears": ch.get("fears", "unspecified"),
            "voice_id": ch.get("voice_id", "voice_0"),
        },
        "relationships": ch.get("relationships", {}),
    }
    identity_path.write_text(json.dumps(identity_data, indent=2), encoding="utf-8")
    return identity_path


def generate_character_references(
    project_dir: Path,
    characters: list[dict[str, Any]],
    template_ids: list[str],
    backend: str = "procedural",
    diffusers_cfg: dict[str, Any] | None = None,
    auto_approve: bool = False,
) -> list[dict[str, Any]]:
    """Create persistent Character Bible assets. Characters start unapproved unless auto_approve=True."""
    chars_root = project_dir / "characters"
    chars_root.mkdir(parents=True, exist_ok=True)
    updated: list[dict[str, Any]] = []
    dcfg = diffusers_cfg or {}

    for ch in characters:
        cid = ch["char_id"]
        cdir = chars_root / cid
        canon_dir = cdir / "canonical"
        canon_dir.mkdir(parents=True, exist_ok=True)

        canon_refs: dict[str, str] = {}
        anchor_path: Path | None = None
        for view in ("front", "side", "three_quarter"):
            out = canon_dir / f"{view}.png"
            if not out.exists():
                if backend == "diffusers":
                    _render_ref_with_sd15(ch, view, out, template=None, diffusers_cfg=dcfg, anchor_ref=anchor_path)
                else:
                    _draw_test_placeholder_portrait(ch, (512, 640), view, template=None).save(out)
            if view == "front":
                anchor_path = out
            canon_refs[view] = str(out)

        sheet_out = canon_dir / "character_sheet.png"
        if not sheet_out.exists():
            sheet = Image.new("RGB", (512 * 3, 640), (16, 18, 26))
            for i, view in enumerate(("front", "side", "three_quarter")):
                sheet.paste(Image.open(canon_refs[view]), (i * 512, 0))
            sheet.save(sheet_out)
        canon_refs["character_sheet"] = str(sheet_out)
        ch["canonical_refs"] = canon_refs

        style_refs = ch.get("style_refs", {})
        for tid in template_ids:
            tpl = load_template(tid)
            sdir = cdir / "styles" / tid
            sdir.mkdir(parents=True, exist_ok=True)
            out = sdir / "front.png"
            if not out.exists():
                if backend == "diffusers":
                    _render_ref_with_sd15(ch, "front", out, template=tpl, diffusers_cfg=dcfg, anchor_ref=anchor_path)
                else:
                    _draw_test_placeholder_portrait(ch, (512, 640), "front", template=tpl).save(out)
            style_refs[tid] = {"front": str(out)}
        ch["style_refs"] = style_refs
        ch["approved"] = bool(ch.get("approved", False) or auto_approve)
        write_identity_json(cdir, ch)
        updated.append(ch)

    return updated


def approve_characters(project_dir: Path, characters: list[dict[str, Any]], char_id: str | None = None) -> list[dict[str, Any]]:
    """Explicitly approve one or all character designs and update identity.json."""
    for ch in characters:
        if char_id is None or ch["char_id"] == char_id:
            ch["approved"] = True
            write_identity_json(project_dir / "characters" / ch["char_id"], ch)
    return characters
