"""Local Visual Generation Engine (explicit SD 1.5 diffusers adapter + procedural template renderer)."""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from animecut.core.config import get_logger
from animecut.core.media import get_vram_status, load_font as _font
from animecut.templates.registry import load_template
from animecut.visual_generation.conditioning import (
    CLIPPromptBudgeter,
    GenerationResult,
    compute_generation_fingerprint,
    generate_with_reference_conditioning,
    is_cache_valid,
    measure_vram_mb,
    reset_vram_peak,
    resolve_reference_image,
    write_cache_meta,
)

logger = get_logger("visual_gen")
_PIPELINE_CACHE: dict[str, tuple[Any, Any]] = {}


def _apply_halftone(img: Image.Image, step: int = 12) -> Image.Image:
    arr = np.array(img, dtype=np.float32)
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    pattern = ((np.sin(xx * (2 * math.pi / step)) * np.sin(yy * (2 * math.pi / step))) * 10.0)[:, :, None]
    arr = np.clip(arr + pattern, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def render_procedural_panel(
    shot: dict[str, Any],
    characters: list[dict[str, Any]],
    template: dict[str, Any],
    out_path: Path,
    size: tuple[int, int] = (768, 1344),
) -> Path:
    """Deterministic, 100% local illustrated motion-comic panel matching the exact template & Character Bible."""
    from animecut.templates.registry import hex_to_rgb
    w, h = size
    pal = template["palette"]
    bg_a = hex_to_rgb(pal["background"][0])
    bg_b = hex_to_rgb(pal["background"][min(1, len(pal["background"]) - 1)])
    prim = hex_to_rgb(pal["primary"][0])
    acc = hex_to_rgb(pal["accent"][0])
    ink = hex_to_rgb(pal["ink"])
    pp = template.get("post_process", {})

    # Smooth layered gradient backdrop
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    grad = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(3):
        grad[:, :, c] = np.clip(bg_a[c] * (1.0 - yy) + bg_b[c] * yy, 0, 255).astype(np.uint8)
    img = Image.fromarray(grad)
    draw = ImageDraw.Draw(img)

    # Seed deterministic composition from shot_id
    seed = int.from_bytes(hashlib.sha256(shot["shot_id"].encode()).digest()[:4], "big")
    rng = np.random.default_rng(seed)

    # Graphic environmental rays / skyline / speedlines based on shot emotion
    tone = shot.get("emotional_tone", "neutral")
    if shot.get("shot_type") == "action" or tone in ("action", "intense"):
        cx, cy = w // 2, int(h * 0.45)
        for _ in range(28):
            ang = float(rng.uniform(0, 2 * math.pi))
            r0 = float(rng.uniform(120, 240))
            r1 = float(max(w, h))
            x0, y0 = cx + math.cos(ang) * r0, cy + math.sin(ang) * r0
            x1, y1 = cx + math.cos(ang) * r1, cy + math.sin(ang) * r1
            draw.line([(x0, y0), (x1, y1)], fill=acc, width=int(rng.integers(2, 6)))
    else:
        # Subtle layered horizon / architectural silhouettes
        base_y = int(h * 0.62)
        for i in range(6):
            bw = int(rng.integers(90, 220))
            bx = int(i * (w / 5) - 30)
            bh = int(rng.integers(120, 320))
            shade = tuple(max(0, int(c * 0.68)) for c in bg_b)
            draw.rectangle([bx, base_y - bh, bx + bw, h], fill=shade)

    # Dramatic light shaft / rim glow behind character
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([w // 2 - 260, int(h * 0.22), w // 2 + 260, int(h * 0.62)], fill=(*prim, 110))
    glow = glow.filter(ImageFilter.GaussianBlur(70))
    img = Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Composite consistent character reference silhouettes from Character Bible
    char_map = {c["char_id"]: c for c in characters}
    cids = shot.get("character_ids", [])
    if cids:
        n = min(2, len(cids))
        for idx, cid in enumerate(cids[:n]):
            c = char_map.get(cid)
            ref_path = c.get("style_refs", {}).get(shot["style_id"], {}).get("front") if c else None
            if ref_path and Path(ref_path).exists():
                ref = Image.open(ref_path).convert("RGB")
                scale = 1.05 if shot.get("shot_type") in ("close_up", "extreme_close_up") else (0.78 if n == 2 else 0.88)
                rw = int(ref.width * scale)
                rh = int(ref.height * scale)
                ref = ref.resize((rw, rh), Image.Resampling.LANCZOS)
                px = (w - rw) // 2 if n == 1 else int((idx + 0.5) * (w / n) - rw // 2)
                py = int(h * 0.27)
                # Crisp comic panel border framing the character
                draw.rectangle([px - 6, py - 6, px + rw + 6, py + rh + 6], fill=ink)
                img.paste(ref, (px, py))

    # Top comic metadata tag (cold-open badge or location card)
    draw = ImageDraw.Draw(img)
    if shot.get("is_cold_open"):
        draw.rectangle([32, 42, 310, 96], fill=acc, outline=ink, width=4)
        draw.text((52, 54), "COLD OPEN", font=_font(30), fill=ink)
    else:
        loc_label = str(shot.get("location", "")).upper()[:24]
        draw.rectangle([32, 42, 32 + max(180, len(loc_label) * 16), 90], fill=(12, 14, 22))
        draw.text((48, 52), loc_label, font=_font(22), fill=(255, 255, 255))

    # Template post-processing (halftone / grain / contrast)
    if pp.get("halftone"):
        img = _apply_halftone(img, step=10)
    grain = float(pp.get("grain", 0))
    if grain > 0:
        arr = np.array(img, dtype=np.float32)
        noise = rng.normal(0, grain, arr.shape)
        img = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def load_local_sd15_pipeline(model_path: str | Path, cfg: dict[str, Any] | None = None):
    """Shared local SD 1.5 FP16 loader (attention slicing + VAE slicing + CPU offload). No cloud fallback."""
    try:
        import torch
        from diffusers import StableDiffusionPipeline
    except ImportError as exc:
        raise RuntimeError(
            "Local 'diffusers' backend requested, but diffusers/transformers/accelerate are not installed. "
            "Use .venv_gpu or --backend procedural."
        ) from exc

    cfg = cfg or {}
    mp = Path(model_path)
    if not mp.exists():
        raise FileNotFoundError(
            f"Local SD 1.5 model directory not found at '{mp}'. "
            "No silent cloud fallback is performed."
        )

    logger.info("Diffusers VRAM status: %s", get_vram_status())
    dtype = torch.float16 if (torch.cuda.is_available() and cfg.get("torch_dtype", "float16") == "float16") else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(
        str(mp),
        dtype=dtype,
        variant="fp16" if dtype == torch.float16 else None,
        local_files_only=True,
        safety_checker=None,
    )
    if cfg.get("attention_slicing", True):
        pipe.enable_attention_slicing()
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    if torch.cuda.is_available() and cfg.get("cpu_offload", True):
        pipe.enable_model_cpu_offload()
    elif torch.cuda.is_available():
        pipe.to("cuda")
    return pipe


def _get_cached_sd15_pipes(model_path: str, cfg: dict[str, Any]) -> tuple[Any, Any]:
    """Load txt2img + shared-weight img2img pipelines ONCE per process to avoid reload overhead."""
    if model_path not in _PIPELINE_CACHE:
        from diffusers import StableDiffusionImg2ImgPipeline
        t2i = load_local_sd15_pipeline(model_path, cfg)
        i2i = StableDiffusionImg2ImgPipeline(**t2i.components)
        _PIPELINE_CACHE[model_path] = (t2i, i2i)
    return _PIPELINE_CACHE[model_path]


def _compose_shot_scene_prompt(shot: dict[str, Any]) -> str:
    """Consume structured storyboard composition fields directly inside image generation."""
    parts = [
        f"{shot.get('shot_type', 'medium').replace('_', ' ')}",
        f"{shot.get('camera_angle', 'eye level').replace('_', ' ')} angle",
    ]
    if shot.get("pose"):
        parts.append(shot["pose"])
    if shot.get("facial_expression") and shot["facial_expression"] != "neutral":
        parts.append(f"{shot['facial_expression']} expression")
    if shot.get("environment") or shot.get("location"):
        parts.append(shot.get("environment") or shot.get("location"))
    if shot.get("lighting"):
        parts.append(shot["lighting"])
    if shot.get("visual_description"):
        parts.append(shot["visual_description"][:140])
    return ", ".join(p.strip() for p in parts if p and p.strip())


def _generate_with_diffusers(
    shot: dict[str, Any],
    characters: list[dict[str, Any]],
    template: dict[str, Any],
    out_path: Path,
    cfg: dict[str, Any],
) -> GenerationResult:
    """Generate a shot with local SD 1.5 using token-aware prompting, fingerprint cache & ref conditioning."""
    model_path = str(cfg.get("model_path", "models/sd15_local"))
    budgeter = CLIPPromptBudgeter(model_path)

    char_map = {c["char_id"]: c for c in characters}
    id_prompt = "; ".join(
        f"{char_map[cid]['name']}, {char_map[cid]['hair_color']} {char_map[cid]['hair_style']}, {char_map[cid]['clothing_default']}"
        for cid in shot.get("character_ids", []) if cid in char_map
    )
    style_mods = template.get("prompt_modifiers", {}).get("positive", "")
    neg = str(template.get("prompt_modifiers", {}).get("negative", ""))
    pos, tok_count = budgeter.budget(id_prompt, _compose_shot_scene_prompt(shot), style_mods)

    ref_path = resolve_reference_image(shot, characters)
    rw, rh = cfg.get("resolution", [512, 640])
    steps = int(cfg.get("num_inference_steps", 20))
    guidance = float(cfg.get("guidance_scale", 7.5))
    strength = 0.65 if shot.get("shot_type") != "action" else 0.72
    seed = abs(int.from_bytes(hashlib.sha256(shot["shot_id"].encode()).digest()[:4], "big"))

    fp = compute_generation_fingerprint(
        pos, neg, shot.get("style_id", "anime"), model_path, ref_path, seed,
        {"w": int(rw), "h": int(rh), "steps": steps, "cfg": guidance, "strength": strength},
    )
    if is_cache_valid(out_path, fp):
        return GenerationResult(
            image_path=str(out_path), backend="diffusers", conditioned=bool(ref_path),
            cached=True, token_count=tok_count, reference_used=ref_path,
        )

    t2i, i2i = _get_cached_sd15_pipes(model_path, cfg)
    reset_vram_peak()
    t0 = time.perf_counter()
    image, conditioned, fallback_reason = generate_with_reference_conditioning(
        txt2img_pipe=t2i,
        img2img_pipe=i2i,
        prompt=pos,
        negative_prompt=neg,
        ref_image_path=ref_path,
        width=int(rw),
        height=int(rh),
        steps=steps,
        guidance_scale=guidance,
        strength=strength,
        seed=seed,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    peak_vram = measure_vram_mb()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)
    write_cache_meta(out_path, fp, {"backend": "diffusers", "tokens": tok_count, "conditioned": conditioned})
    return GenerationResult(
        image_path=str(out_path),
        backend="diffusers",
        conditioned=conditioned,
        cached=False,
        token_count=tok_count,
        elapsed_sec=elapsed,
        peak_vram_mb=peak_vram,
        reference_used=ref_path if conditioned else None,
        fallback_reason=fallback_reason,
    )


def generate_shot_image(
    shot: dict[str, Any],
    characters: list[dict[str, Any]],
    out_path: Path,
    backend: str = "procedural",
    diffusers_cfg: dict[str, Any] | None = None,
) -> GenerationResult:
    """Common generation interface returning GenerationResult for BOTH procedural and diffusers backends."""
    template = load_template(shot.get("style_id", "anime"))
    if backend == "diffusers":
        return _generate_with_diffusers(shot, characters, template, out_path, diffusers_cfg or {})

    ref_used = resolve_reference_image(shot, characters)
    fp = compute_generation_fingerprint(
        _compose_shot_scene_prompt(shot), "", shot.get("style_id", "anime"), "procedural", ref_used, 0, {"backend": "procedural"}
    )
    if is_cache_valid(out_path, fp):
        return GenerationResult(
            image_path=str(out_path), backend="procedural", conditioned=bool(ref_used), cached=True, reference_used=ref_used
        )
    t0 = time.perf_counter()
    p = render_procedural_panel(shot, characters, template, out_path)
    write_cache_meta(p, fp, {"backend": "procedural"})
    return GenerationResult(
        image_path=str(p),
        backend="procedural",
        conditioned=bool(ref_used),
        cached=False,
        elapsed_sec=round(time.perf_counter() - t0, 3),
        reference_used=ref_used,
    )
