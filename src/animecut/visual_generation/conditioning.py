"""Shared token-aware CLIP prompt budgeting, GenerationResult interface, and reference conditioning."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from animecut.core.config import get_logger

logger = get_logger("conditioning")

CLIP_MAX_TOKENS = 75  # Reserve 2 tokens for BOS/EOS inside SD 1.5 CLIP's 77-token window


def compute_generation_fingerprint(
    prompt: str,
    negative_prompt: str,
    style_id: str,
    model_path: str,
    ref_image_path: str | None,
    seed: int,
    params: dict[str, Any],
) -> str:
    """Version-aware cache key: invalidates shot automatically if ref, prompt, style, model, or seed changes."""
    ref_hash = "none"
    if ref_image_path and Path(ref_image_path).exists():
        ref_hash = hashlib.sha256(Path(ref_image_path).read_bytes()).hexdigest()[:16]
    payload = {
        "prompt": prompt,
        "negative": negative_prompt,
        "style_id": style_id,
        "model_path": model_path,
        "ref_hash": ref_hash,
        "seed": seed,
        "params": params,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def is_cache_valid(image_path: Path, expected_fingerprint: str) -> bool:
    meta_path = image_path.with_suffix(".meta.json")
    if not image_path.exists() or image_path.stat().st_size <= 10_000 or not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return meta.get("fingerprint") == expected_fingerprint
    except Exception:
        return False


def write_cache_meta(image_path: Path, fingerprint: str, extra: dict[str, Any] | None = None) -> None:
    meta = {"fingerprint": fingerprint, **(extra or {})}
    image_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


@dataclass
class GenerationResult:
    """Common output structure returned by BOTH procedural and diffusers backends."""
    image_path: str
    backend: str
    conditioned: bool
    cached: bool = False
    token_count: int = 0
    elapsed_sec: float = 0.0
    peak_vram_mb: float = 0.0
    reference_used: str | None = None
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CLIPPromptBudgeter:
    """Token-aware prompt trimmer using the actual SD 1.5 CLIPTokenizer when available locally."""

    def __init__(self, model_dir: str | Path = "models/sd15_local"):
        self._tokenizer = None
        tok_dir = Path(model_dir) / "tokenizer"
        if tok_dir.exists():
            try:
                from transformers import CLIPTokenizer
                self._tokenizer = CLIPTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
            except Exception as exc:
                logger.warning("Could not load local CLIPTokenizer (%s); using word estimate.", exc)

    def count_tokens(self, text: str) -> int:
        if self._tokenizer is not None:
            return len(self._tokenizer.encode(text, add_special_tokens=False))
        # Conservative fallback estimate (~1.3 tokens/word)
        return int(len(text.split()) * 1.3)

    def budget(
        self,
        identity_prompt: str,
        scene_prompt: str,
        style_modifiers: str,
        max_tokens: int = CLIP_MAX_TOKENS,
    ) -> tuple[str, int]:
        """Keep immutable identity + scene action first; trim lower-priority style clauses to fit CLIP."""
        core_parts = [p.strip() for p in (identity_prompt, scene_prompt) if p and p.strip()]
        style_clauses = [c.strip() for c in style_modifiers.split(",") if c.strip()]

        def _join(parts: list[str], styles: list[str]) -> str:
            return ", ".join(parts + styles)

        # 1. Include as many style modifier clauses as fit cleanly
        kept_styles: list[str] = []
        for clause in style_clauses:
            cand = _join(core_parts, kept_styles + [clause])
            if self.count_tokens(cand) <= max_tokens:
                kept_styles.append(clause)
            else:
                break

        prompt = _join(core_parts, kept_styles)
        # 2. If even core identity + scene exceeds max_tokens, trim trailing words from scene_prompt only
        if self.count_tokens(prompt) > max_tokens and len(core_parts) == 2:
            scene_words = core_parts[1].split()
            while scene_words and self.count_tokens(_join([core_parts[0], " ".join(scene_words)], [])) > max_tokens:
                scene_words.pop()
            prompt = _join([core_parts[0], " ".join(scene_words).rstrip(",;")], [])
        # 3. Last resort: trim trailing words from identity
        if self.count_tokens(prompt) > max_tokens:
            words = prompt.split()
            while words and self.count_tokens(" ".join(words)) > max_tokens:
                words.pop()
            prompt = " ".join(words).rstrip(",;")

        return prompt, self.count_tokens(prompt)


def resolve_reference_image(shot: dict[str, Any], characters: list[dict[str, Any]]) -> str | None:
    """Resolve the best approved style-specific or canonical character reference image for a shot."""
    for ref in shot.get("reference_assets", []):
        if ref and Path(ref).exists():
            return str(ref)
    char_map = {c["char_id"]: c for c in characters}
    style_id = shot.get("style_id", "anime")
    for cid in shot.get("character_ids", []):
        c = char_map.get(cid)
        if not c:
            continue
        sr = c.get("style_refs", {}).get(style_id, {}).get("front")
        if sr and Path(sr).exists():
            return str(sr)
        cr = c.get("canonical_refs", {}).get("front")
        if cr and Path(cr).exists():
            return str(cr)
    return None


def generate_with_reference_conditioning(
    txt2img_pipe: Any,
    img2img_pipe: Any | None,
    prompt: str,
    negative_prompt: str,
    ref_image_path: str | None,
    width: int = 512,
    height: int = 640,
    steps: int = 20,
    guidance_scale: float = 7.5,
    strength: float = 0.65,
    seed: int = 42,
) -> tuple[Image.Image, bool, str | None]:
    """Run reference-conditioned img2img when a ref is supplied; fall back cleanly to txt2img on error."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    if ref_image_path and img2img_pipe is not None and Path(ref_image_path).exists():
        try:
            ref_img = Image.open(ref_image_path).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            out = img2img_pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                image=ref_img,
                strength=strength,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=gen,
            ).images[0]
            return out, True, None
        except Exception as exc:
            logger.warning("Reference conditioning failed (%s); falling back to unconditioned txt2img.", exc)
            fallback_reason = str(exc)
    else:
        fallback_reason = "no_reference_image" if not ref_image_path else "img2img_unavailable"

    gen = torch.Generator(device="cpu").manual_seed(seed)
    out = txt2img_pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        generator=gen,
    ).images[0]
    return out, False, fallback_reason


def measure_vram_mb() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    except Exception:
        pass
    return 0.0


def reset_vram_peak() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass
