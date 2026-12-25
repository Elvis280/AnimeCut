# AnimeCut — AI-Powered AMV Generation Engine

Automated local anime reel studio following:
`Input → Understand → Discover → Select → Edit → Render → Archive`

Powered by **FFmpeg (`h264_nvenc` on RTX 3050)**, **OpenCV**, **Pillow**, **Whisper**, **Gradio 6**, and **local Ollama** (`qwen2.5:7b` + `nomic-embed-text:latest`), guided by `style reference/style_sheet.md`.

## Quick Start (Studio UI)

```powershell
python app.py
```

Opens at `http://127.0.0.1:7860` with 5 tabs:
1. **Ingest & Library** — manual scan of `input/<anime>/` (and legacy `raw videos/`), SHA-256 deduplication, full-episode scene/audio/motion/keyframe caching (with optional full **Whisper** transcription and optional local Ollama **vision** captioning), `nomic-embed-text` embedding, and safe archiving to `processed_sources/<anime>/`.
2. **Auto Generate** — one-click episode-level reel planning & NVENC rendering (`dialogue_hook`, `action_drop`, `climax_recap`). Uses `resolve_episode_source()` so archived episodes remain renderable.
3. **Cross-Episode Search** — semantic search across all analyzed episodes with keyframe gallery, montage manifest JSON, **clip validation, and multi-source compilation rendering**.
4. **Custom Editor** — manual JSON edit-plan editor with optional Whisper transcript slice & Ollama refinement.
5. **Exports & Logs** — inspect rendered reels table and `logs/engine.log`.

## Known Scope Notes
- **Semantic Search Quality**: By default, embeddings are built from multi-feature metadata (`motion_score`, `audio_rms`, `brightness`, `cut_score`, `tag`). For true dialogue/character/visual search (e.g., *"Gojo using Hollow Purple"*), run `analyze --whisper` and pull a local vision model (e.g., `ollama pull qwen2.5vl:3b`) then run `analyze --vision --force && embed`.
- **Automatic Folder Watching**: Ingestion is currently manually triggered (`python -m pipeline scan` or UI button). Watchdog filesystem auto-watching + file-stability checks are planned after pipeline hardening.

## CLI Commands

```powershell
python -m pipeline init
python -m pipeline scan
python -m pipeline analyze [--whisper] [--vision] [--force]
python -m pipeline embed
python -m pipeline search "dark dramatic fast cut action fight climax"
python -m pipeline cross-render "dark dramatic fight climax" --render
python -m pipeline generate --episode-id 1 --categories dialogue_hook action_drop --render
python -m pipeline status
```

## Folder Layout

```text
reel_vids/
├── input/<anime_name>/          # Drop raw episodes here
├── processed_sources/<anime>/   # Archived source videos (still renderable via fallback resolver)
├── library/                     # SQLite DB (engine.db) + cached keyframes/
├── music/                       # Drop phonk/montagem MP3/WAV tracks here
├── sfx/                         # Risers, booms, whooshes, glitches
├── style reference/             # style_sheet.md
├── export/<anime>/<ep>/<cat>/   # Rendered Reels/Shorts
├── logs/                        # engine.log
├── pipeline/                    # config, db, ingest, analyzer, planner, cross_episode, archive
├── reel_engine.py               # Single- & multi-source NVENC rendering engine
└── app.py                       # Unified Gradio Studio UI
```
