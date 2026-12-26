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

## Local Hardware & Verified SD 1.5 Benchmarks

Measured on **NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MB` VRAM)** with **`.venv_gpu`** (Python 3.12, `torch 2.14.1+cu126`, `diffusers 0.43.0`, offline FP16 weights cached in `models/sd15_local/`):

- **Model Load (`FP16` + attention/VAE slicing + `model_cpu_offload`)**: **`1.07s`**
- **`txt2img` (`512×640`, 20 steps)**: **`16.09s`**, peak VRAM **`2138.9 MB`** (52% of 4 GB)
- **`img2img` (`512×640`, 20 steps)**: **`7.06s–7.84s`**, peak VRAM **`2303.4 MB`** (56% of 4 GB; ~1.7 GB headroom)
- **All 4 templates** (`anime`, `graphic_noir`, `risograph`, `super_flat`) render distinctly from the same seed & reference.
- **FFmpeg Encoding**: `h264_nvenc` verified active on RTX 3050.
- **Prompt Budgeting**: `compose_prompt()` now caps prompts to stay within CLIP's 77-token budget (prioritizing character identity + scene action before template modifiers).

### Run the Real SD 1.5 GPU Validation
```powershell
.venv_gpu\Scripts\python.exe scripts/validate_sd15.py
```

### Current Known Limitations
- **`img2img` pose lock**: Pixel-space `img2img` conditioning preserves identity across shots, but keeps poses close to the front-bust reference. **Next step**: Add **IP-Adapter** cross-attention conditioning for true pose freedom with consistent faces/outfits, plus an anime-tuned SD 1.5 checkpoint.
- **Character consistency check**: Uses reference verification + HSV continuity (not face-ID recognition yet).
- **Local TTS**: Uses **Piper** if `.onnx` models are placed in `models/piper/`, otherwise offline **Windows `System.Speech.Synthesis` (SAPI)** with per-character voice selection.
- **Local LLM (optional)**: Uses installed **Ollama** (`qwen2.5:7b`) when `--ollama` is passed; deterministic parser works completely offline without it.

---

## Running Tests

```powershell
python -m pytest -v
```
