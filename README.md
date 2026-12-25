# AnimeCut v2 — Local AI Motion-Comic Generation & Template Engine

A **100% local, CLI-first, script-driven AI Motion-Comic Generation and Template Engine** built for constrained hardware (**RTX 3050 4 GB VRAM, 16 GB RAM, AMD Ryzen 7**).

Takes a complete story or screenplay (`.txt`, `.md`, `.fountain`) and transforms it into a complete illustrated motion-comic MP4 using a configurable visual template, persistent Character Bible, mandatory cold-open hook, scene-matched camera motion, offline voiceovers, deterministic EDL rendering, and resumable SQLite checkpoints.

> No paid APIs · No cloud inference · No Gradio UI · No fixed duration limits

---

## Quick Start (CLI Workflow)

```powershell
# 1. Verify workspace, templates, GPU/NVENC, and VRAM
python cli.py init
python cli.py templates

# 2. Create a project from a script file
python cli.py create demo tests/sample_script.txt --template graphic_noir

# 3. Run stage-by-stage (every stage is checkpointed & resumable)
python cli.py analyze demo              # Add --ollama to refine tones with local Ollama
python cli.py characters demo           # Persistent Character Bible + canonical & style refs
python cli.py storyboard demo           # Cold-open teaser + complete chronological story
python cli.py generate demo             # Illustrations (--backend procedural|diffusers) + offline TTS
python cli.py render demo               # Animate shots, build EDL, mix audio, run QA
python cli.py export demo               # Copy verified MP4 to output/demo.mp4

# Or resume any interrupted project from the first incomplete stage
python cli.py resume demo
python cli.py status demo
```

---

## Visual Art Templates (`templates/`)

Implemented and configurable via YAML (`single_style` default, or `--mode multi_style`):
- `anime` — Crisp cel-shaded modern anime illustration
- `graphic_noir` — High-contrast monochrome noir with crimson accents & halftone shadows
- `risograph` — Limited-ink indie print with cream paper grain & halftone dots
- `super_flat` — Bold flat-plane pop art with sharp graphic outlines

New templates (`neon_punk`, `cartoon_modern`, `neo_expressionism`) can be added simply by creating `templates/<id>/style.yaml`.

---

## Architecture (`src/animecut/`)

```text
AnimeCut/
├── cli.py                       # CLI entry point (animecut / python cli.py)
├── pyproject.toml               # Package & pytest config
├── config/
│   ├── settings.yaml            # Hardware, VRAM budget, render & cold-open defaults
│   └── models.yaml              # Local Ollama, SD 1.5 diffusers & TTS configuration
├── templates/                   # anime, graphic_noir, risograph, super_flat
├── src/animecut/
│   ├── core/                    # config.py, models.py, media.py (FFmpeg/FFprobe/NVENC/VRAM)
│   ├── storage/                 # db.py (per-project SQLite WAL checkpoints & continuity log)
│   ├── ingestion/               # script_loader.py (TXT/MD/Fountain + SHA-256 versioning)
│   ├── script_analysis/         # analyzer.py (scenes, characters, emotion, cold-open, optional Ollama)
│   ├── character/               # bible.py (immutable identity + canonical & style-specific refs)
│   ├── templates/               # registry.py (YAML template loader & prompt composer)
│   ├── storyboard/              # planner.py (shot planning, cold open, NO duration cap)
│   ├── visual_generation/       # generator.py (explicit diffusers SD 1.5 + procedural local backend)
│   ├── consistency/             # verifier.py (reference check, HSV continuity score, drift log)
│   ├── animation/               # motion.py (pan, zoom, dolly, parallax, shake, flash, particles, captions)
│   ├── audio/                   # engine.py (Piper -> offline Windows SAPI -> cached WAV)
│   ├── rendering/               # edl_renderer.py (deterministic EDL + FFmpeg concat/mix/loudnorm)
│   ├── quality/                 # qa.py (streams, duration, blackdetect QA)
│   └── orchestration/           # pipeline.py (resumable stage orchestrator)
├── tests/
│   ├── sample_script.txt
│   └── test_animecut.py
├── requirements.txt
└── README.md
```

---

## Local Hardware & Model Compatibility Notes

Detected on this machine:
- **GPU**: NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MB` VRAM) — FFmpeg **`h264_nvenc` works**.
- **PyTorch**: Currently installed as **`torch 2.16.0+cpu`** (`CUDA: False`). To enable local Stable Diffusion 1.5 (`--backend diffusers`), install CUDA-enabled PyTorch + `diffusers`/`transformers`/`accelerate` and place local SD 1.5 weights under `models/sd15_local/`.
- **Image Generation Backends**:
  - `procedural` *(default until local SD weights are installed)*: 100% local, deterministic, template-styled motion-comic panels using canonical Character Bible references.
  - `diffusers`: Local SD 1.5 pipeline with FP16, attention slicing, sequential CPU offload, and `local_files_only=True` — **never silently falls back to cloud APIs**.
- **Local TTS**: Uses **Piper** if installed with `.onnx` voice models under `models/piper/`, otherwise falls back automatically to built-in offline **Windows `System.Speech.Synthesis` (SAPI)** with per-character voice selection.
- **Local LLM (optional)**: Uses installed **Ollama** (`qwen2.5:7b`) when `--ollama` is passed; deterministic parser works completely offline without it.

---

## Running Tests

```powershell
python -m pytest -v
```
