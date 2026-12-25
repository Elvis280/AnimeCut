# AI-Powered AMV Generation Engine

Automated local anime reel studio following:
`Input → Understand → Discover → Select → Edit → Render → Archive`

Powered by **FFmpeg (`h264_nvenc` on RTX 3050)**, **OpenCV**, **Pillow**, **Whisper**, **Gradio 6**, and **local Ollama** (`qwen2.5:7b` + `nomic-embed-text:latest`), guided by `style reference/style_sheet.md`.

## Quick Start (Studio UI)

```powershell
python app.py
```

Opens at `http://127.0.0.1:7860` with 5 tabs:
1. **Ingest & Library** — scan `input/<anime>/` (and legacy `raw videos/`), deduplicate via SHA-256 fingerprint, analyze scenes once into SQLite, embed with `nomic-embed-text`, and archive verified sources.
2. **Auto Generate** — one-click episode-level reel planning & NVENC rendering (`dialogue_hook`, `action_drop`, `climax_recap`).
3. **Cross-Episode Search** — natural-language semantic search across all analyzed episodes with keyframe gallery & montage manifest JSON.
4. **Custom Editor** — manual JSON edit-plan editor with optional Whisper transcript slice & Ollama refinement.
5. **Exports & Logs** — inspect rendered reels table and `logs/engine.log`.

## CLI Commands

```powershell
python -m pipeline init
python -m pipeline scan
python -m pipeline analyze
python -m pipeline embed
python -m pipeline search "dark dramatic fast cut action fight climax"
python -m pipeline generate --episode-id 1 --categories dialogue_hook action_drop --render
python -m pipeline status
```

## Folder Layout

```text
reel_vids/
├── input/<anime_name>/          # Drop raw episodes here
├── processed_sources/<anime>/   # Archived source videos
├── library/                     # SQLite DB (engine.db) + cached keyframes/
├── music/                       # Drop phonk/montagem MP3/WAV tracks here
├── sfx/                         # Risers, booms, whooshes, glitches
├── style reference/             # style_sheet.md
├── export/<anime>/<ep>/<cat>/   # Rendered Reels/Shorts
├── logs/                        # engine.log
├── pipeline/                    # config, db, ingest, analyzer, planner, cross_episode, archive
├── reel_engine.py               # Rendering engine (NVENC, flashes, zoom punch, shake, captions)
└── app.py                       # Unified Gradio Studio UI
```
