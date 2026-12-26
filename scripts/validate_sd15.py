"""
Milestone Validation Script: Real Local SD 1.5 on RTX 3050 (4GB VRAM)
Steps covered:
  1. Verify CUDA PyTorch & Diffusers
  2. Download local FP16 SD 1.5 weights to models/sd15_local (once, offline thereafter)
  3. Generate 1 AI character reference sheet (Ren)
  4. Generate 5 different shots (comparing unconditioned txt2img vs reference-conditioned img2img)
  5. Compare all 4 templates (anime, graphic_noir, risograph, super_flat)
  6. Measure peak VRAM (MB) & generation time (s) -> validation/benchmark_report.json
  7. Render a short motion-comic MP4 from the 5 real AI shots
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image, ImageDraw

from animecut.animation.motion import animate_shot_to_clip
from animecut.core.models import EDL, EDLSegment
from animecut.rendering.edl_renderer import render_edl
from animecut.templates.registry import compose_prompt, load_template
from animecut.visual_generation.generator import load_local_sd15_pipeline

OUT_DIR = ROOT / "validation"
MODEL_DIR = ROOT / "models" / "sd15_local"
MODEL_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"

CHAR_IDENTITY = (
    "Ren, young man, sharp jawline, messy midnight black layered hair, bright amber eyes, "
    "small scar across left cheek, dark high-collar armored coat with crimson scarf"
)

SHOTS = [
    ("shot_01_closeup",   "extreme close-up portrait, intense gaze, wind blowing hair, dawn mist", "close_up", "slow_push_in", 0.55),
    ("shot_02_dialogue",  "medium shot standing on ruined stone bridge, speaking calmly, soft rim light", "medium", "slow_push_in", 0.65),
    ("shot_03_action",    "dynamic action pose slashing forward with glowing sword, sparks and lightning, night", "action", "whip_pan_zoom", 0.72),
    ("shot_04_suspense",  "standing in dark doorway silhouette, half face lit by moonlight, rain falling", "wide", "slow_zoom_in", 0.68),
    ("shot_05_emotional", "quiet moment looking up at golden sky, gentle breeze, emotional expression", "emotional_insert", "gentle_drift_hold", 0.60),
]


def ensure_local_sd15() -> Path:
    if (MODEL_DIR / "model_index.json").exists():
        print(f"[OK] Local SD 1.5 weights found at {MODEL_DIR}")
        return MODEL_DIR
    print(f"[DL] Downloading FP16 SD 1.5 weights to {MODEL_DIR} (one-time)...")
    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id=MODEL_REPO,
        local_dir=str(MODEL_DIR),
        token=False,
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "tokenizer/*",
            "text_encoder/config.json",
            "text_encoder/model.fp16.safetensors",
            "unet/config.json",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.fp16.safetensors",
            "feature_extractor/*",
        ],
    )
    print(f"[OK] Download complete: {MODEL_DIR}")
    return MODEL_DIR


def make_contact_sheet(paths: list[tuple[str, Path]], out_path: Path, tile_size=(384, 512)) -> None:
    cols = min(5, len(paths))
    rows = (len(paths) + cols - 1) // cols
    tw, th = tile_size
    sheet = Image.new("RGB", (cols * tw, rows * (th + 28)), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    for i, (label, p) in enumerate(paths):
        r, c = divmod(i, cols)
        img = Image.open(p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(img, (c * tw, r * (th + 28)))
        draw.text((c * tw + 8, r * (th + 28) + th + 6), label, fill=(240, 240, 250))
    sheet.save(out_path)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this Python environment.")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")

    model_path = ensure_local_sd15()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    txt2img = load_local_sd15_pipeline(model_path, {"torch_dtype": "float16", "attention_slicing": True, "cpu_offload": True})
    load_sec = round(time.perf_counter() - t0, 2)
    print(f"Pipeline loaded in {load_sec}s (FP16 + attention_slicing + vae_slicing + model_cpu_offload)")

    report: dict = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "load_sec": load_sec,
        "resolution": [512, 640],
        "steps": 20,
        "generations": [],
    }

    # 1. Character reference sheet (front portrait anchor)
    anime_tpl = load_template("anime")
    ref_pos, ref_neg = compose_prompt(
        anime_tpl,
        "character reference portrait, front view, neutral dark studio background, centered bust shot, looking at viewer",
        CHAR_IDENTITY,
    )
    torch.cuda.reset_peak_memory_stats()
    tg = time.perf_counter()
    gen = torch.Generator(device="cpu").manual_seed(42)
    ref_img = txt2img(
        prompt=ref_pos, negative_prompt=ref_neg,
        width=512, height=640, num_inference_steps=20, guidance_scale=7.5, generator=gen,
    ).images[0]
    ref_sec = round(time.perf_counter() - tg, 2)
    ref_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    ref_path = OUT_DIR / "char_ref_ren_anime.png"
    ref_img.save(ref_path)
    report["generations"].append({"name": "char_ref_ren_anime", "mode": "txt2img", "sec": ref_sec, "peak_vram_mb": ref_vram})
    print(f"[REF] {ref_path.name} -> {ref_sec}s | peak VRAM {ref_vram} MB")

    # 2. Reuse loaded components for img2img reference conditioning (zero extra VRAM!)
    img2img = StableDiffusionImg2ImgPipeline(**txt2img.components)

    shot_items: list[tuple[str, Path]] = []
    conditioned_paths: list[Path] = []
    for name, desc, _, _, strength in SHOTS:
        pos, neg = compose_prompt(anime_tpl, desc, CHAR_IDENTITY)
        torch.cuda.reset_peak_memory_stats()
        tg = time.perf_counter()
        g = torch.Generator(device="cpu").manual_seed(101 + len(shot_items))
        im = img2img(
            prompt=pos, negative_prompt=neg, image=ref_img,
            strength=strength, num_inference_steps=20, guidance_scale=7.5, generator=g,
        ).images[0]
        sec = round(time.perf_counter() - tg, 2)
        vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        out = OUT_DIR / f"{name}.png"
        im.save(out)
        shot_items.append((name, out))
        conditioned_paths.append(out)
        report["generations"].append({"name": name, "mode": f"img2img(strength={strength})", "sec": sec, "peak_vram_mb": vram})
        print(f"[SHOT] {out.name} -> {sec}s | peak VRAM {vram} MB")

    make_contact_sheet(shot_items, OUT_DIR / "compare_5_shots.png")

    # 3. Compare all 4 templates using the exact same seed & character reference
    tpl_items: list[tuple[str, Path]] = []
    for tid in ("anime", "graphic_noir", "risograph", "super_flat"):
        tpl = load_template(tid)
        pos, neg = compose_prompt(tpl, "dramatic medium portrait in rain, moody light", CHAR_IDENTITY)
        torch.cuda.reset_peak_memory_stats()
        tg = time.perf_counter()
        g = torch.Generator(device="cpu").manual_seed(777)
        im = img2img(
            prompt=pos, negative_prompt=neg, image=ref_img,
            strength=0.62, num_inference_steps=20, guidance_scale=7.5, generator=g,
        ).images[0]
        sec = round(time.perf_counter() - tg, 2)
        vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        out = OUT_DIR / f"template_{tid}.png"
        im.save(out)
        tpl_items.append((tid, out))
        report["generations"].append({"name": f"template_{tid}", "mode": "img2img_style", "sec": sec, "peak_vram_mb": vram})
        print(f"[TPL] {out.name} -> {sec}s | peak VRAM {vram} MB")

    make_contact_sheet(tpl_items, OUT_DIR / "compare_4_templates.png")

    # 4. Render short motion-comic MP4 from the 5 real AI-generated shots
    clips_dir = OUT_DIR / "clips"
    clips_dir.mkdir(exist_ok=True)
    segments = []
    cursor = 0.0
    for idx, ((name, desc, stype, move, _), img_p) in enumerate(zip(SHOTS, conditioned_paths)):
        shot_dict = {
            "shot_id": f"val_{idx + 1:02d}",
            "scene_id": "val_scene",
            "shot_type": stype,
            "camera_movement": move,
            "emotional_tone": "action" if stype == "action" else "suspense",
            "dialogue_speaker": "REN",
            "dialogue_text": desc.split(",")[0].capitalize() + ".",
            "duration_sec": 2.6,
            "image_path": str(img_p),
            "is_cold_open": (idx == 0),
        }
        clip_p = clips_dir / f"val_{idx + 1:02d}.mp4"
        animate_shot_to_clip(shot_dict, clip_p, width=720, height=1280, fps=30, burn_captions=True, use_nvenc=True)
        segments.append(
            EDLSegment(
                order_index=idx, shot_id=shot_dict["shot_id"], scene_id="val_scene",
                clip_path=str(clip_p), audio_path=None, start_sec=cursor, duration_sec=2.6,
                transition="crossfade", caption_speaker="REN", caption_text=shot_dict["dialogue_text"],
            )
        )
        cursor += 2.6

    edl = EDL(
        project_id="sd15_validation", template_id="anime", style_mode="single_style",
        width=720, height=1280, fps=30, total_duration_sec=cursor, segments=segments,
    )
    out_mp4 = OUT_DIR / "sd15_motion_comic.mp4"
    render_edl(edl, out_mp4, edl_json_path=OUT_DIR / "edl.json")
    report["motion_comic_mp4"] = str(out_mp4)
    report["motion_comic_size_mb"] = round(out_mp4.stat().st_size / 1e6, 2)

    (OUT_DIR / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDONE! Saved report -> {OUT_DIR / 'benchmark_report.json'}")
    print(f"Motion-comic MP4 -> {out_mp4} ({report['motion_comic_size_mb']} MB)")


if __name__ == "__main__":
    main()
