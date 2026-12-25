"""
AI-Powered AMV Generation Engine — Unified Local Studio UI
Run: python app.py
Opens in browser at http://127.0.0.1:7860
"""

import json
import os
from datetime import datetime
from pathlib import Path

import gradio as gr

import reel_engine as eng
from pipeline import analyzer, archive, cross_episode, db, ingest, planner
from pipeline.config import LOG_FILE, ensure_directories

ensure_directories()
db.init_db()
NVENC_AVAILABLE = eng.check_nvenc()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _list_raw_videos():
    exts = {".mp4", ".mkv", ".mov", ".webm"}
    return sorted([p.name for p in eng.RAW_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts])


def _list_music_files():
    exts = {".mp3", ".wav", ".m4a", ".flac"}
    files = sorted([p.name for p in eng.MUSIC_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts])
    return ["Synthesized 100 BPM Phonk (built-in)"] + files


def _episode_choices():
    eps = db.list_episodes()
    return [f"#{e['id']} [{e['status']}] {e['anime_name']} — {e['episode_title'][:42]}" for e in eps]


def _parse_ep_id(label: str | None) -> int | None:
    if not label or not label.startswith("#"):
        return None
    try:
        return int(label.split()[0][1:])
    except Exception:
        return None


def _episodes_table():
    rows = []
    for e in db.list_episodes():
        n_scenes = len(db.get_scenes(e["id"]))
        rows.append([e["id"], e["status"], e["anime_name"], e["episode_title"][:48], f"{e['duration_sec']:.1f}s", n_scenes])
    return rows


def _stats_md():
    s = db.summary_stats()
    q = cross_episode.embedding_quality_summary()
    return (
        f"**Episodes:** {s['episodes_total']} (Analyzed: {s['episodes_analyzed']}, Archived: {s['episodes_archived']}) | "
        f"**Cached Scenes:** {s['scenes_total']} (Transcript: {q['with_transcript']}, Vision: {q['with_vision']}) | "
        f"**Rendered Reels:** {s['reels_total']} | "
        f"**GPU NVENC:** {'RTX 3050 Active' if NVENC_AVAILABLE else 'CPU Fallback'}"
    )


def _reels_table():
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT id, scope, anime_name, episode_id, category, duration_sec, size_bytes, verified, output_path "
            "FROM reels ORDER BY id DESC LIMIT 50"
        ).fetchall()
    return [
        [
            r["id"], r["scope"], r["anime_name"], r["episode_id"] or "-",
            r["category"], f"{(r['duration_sec'] or 0):.1f}s",
            f"{(r['size_bytes'] or 0) / 1e6:.2f} MB",
            "YES" if r["verified"] else "NO", r["output_path"],
        ]
        for r in rows
    ]


def _tail_log(n: int = 80) -> str:
    if not LOG_FILE.exists():
        return "(No logs yet.)"
    lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])


def _resolve_music(selected_name, uploaded_path):
    if uploaded_path:
        return uploaded_path
    if selected_name and not selected_name.startswith("Synthesized"):
        p = eng.MUSIC_DIR / selected_name
        if p.exists():
            return str(p)
    return None


# ---------------------------------------------------------------------------
# Tab 1: Ingest & Library Handlers
# ---------------------------------------------------------------------------
def on_scan_and_refresh(include_legacy: bool):
    res = ingest.scan_and_register(include_legacy=include_legacy)
    ch = _episode_choices()
    msg = f"Scan complete — Added: **{res['added']}**, Skipped (dupes): **{res['skipped']}**, Failed: **{res['failed']}**"
    return _stats_md(), _episodes_table(), gr.update(choices=ch, value=ch[0] if ch else None), msg


def on_analyze_all(threshold: float, force: bool, use_whisper: bool, use_vision: bool, progress=gr.Progress()):
    targets = [e for e in db.list_episodes() if force or e["status"] == "registered"]
    if not targets:
        return _stats_md(), _episodes_table(), gr.update(), "All registered episodes are already analyzed."
    out = []
    for idx, ep in enumerate(targets):
        progress((idx + 0.1) / len(targets), desc=f"Analyzing #{ep['id']} {ep['episode_title'][:30]}...")
        r = analyzer.analyze_episode(
            ep["id"], scene_threshold=float(threshold), force=force,
            with_whisper=bool(use_whisper), with_vision=bool(use_vision),
        )
        out.append(f"#{ep['id']}: {r.get('scenes', 0)} scenes ({r.get('action_scenes', 0)} action/climax)")
    progress(1.0, desc="Done!")
    ch = _episode_choices()
    return _stats_md(), _episodes_table(), gr.update(choices=ch, value=ch[0] if ch else None), "Analyzed: " + "; ".join(out)


def on_embed_all(progress=gr.Progress()):
    progress(0.25, desc="Embedding unembedded scenes with nomic-embed-text...")
    res = cross_episode.embed_episode_scenes()
    return _stats_md(), f"Embedded **{res['embedded']}** new scenes into `library/engine.db`."


def on_archive_ep(ep_label: str):
    ep_id = _parse_ep_id(ep_label)
    if not ep_id:
        return _stats_md(), _episodes_table(), "Select an episode first."
    try:
        dest = archive.archive_episode_source(ep_id)
        return _stats_md(), _episodes_table(), f"Archived Episode #{ep_id} → `{dest}`"
    except Exception as e:
        return _stats_md(), _episodes_table(), f"Archive failed: {e}"


# ---------------------------------------------------------------------------
# Tab 2: Auto Generate (Episode-Level)
# ---------------------------------------------------------------------------
def on_auto_generate(
    ep_label, category, use_ollama, model_name,
    selected_music, uploaded_music, fmt, fps, render_now, progress=gr.Progress()
):
    ep_id = _parse_ep_id(ep_label)
    if not ep_id:
        return "", None, "Please select an analyzed episode first."
    mp = _resolve_music(selected_music, uploaded_music)
    w, h = (1080, 1920) if "9:16" in fmt else (1080, 1140)
    progress(0.15, desc=f"Building {category} plan for episode #{ep_id}...")
    try:
        res = planner.generate_episode_reels(
            episode_id=ep_id,
            categories=[category],
            use_ollama=bool(use_ollama),
            model=model_name or "qwen2.5:7b",
            render=bool(render_now),
            width=w,
            height=h,
            fps=int(fps),
            music_path=mp,
        )[0]
        plan_str = json.dumps(res["plan"], indent=2)
        if render_now and res.get("verified"):
            return plan_str, res["output_path"], f"Rendered & verified `{Path(res['output_path']).name}` ({res['size_mb']} MB, {res['duration_sec']}s)."
        elif render_now:
            return plan_str, None, f"Rendered but verification failed: {res['output_path']}"
        return plan_str, None, f"Plan ready (dry run). Check **Render MP4 Now** to export to `{res['output_path']}`."
    except Exception as e:
        return "", None, f"Generation failed: {e}"


# ---------------------------------------------------------------------------
# Tab 3: Cross-Episode Semantic Search
# ---------------------------------------------------------------------------
def on_search(query: str, anime_filter: str, top_k: int):
    if not query.strip():
        return [], [], "{}"
    anime = anime_filter.strip() or None
    try:
        hits = cross_episode.search_scenes(query.strip(), anime_name=anime, top_k=int(top_k))
        rows = [
            [f"{h['similarity']:.3f}", h["episode_id"], h["anime_name"],
             f"{h['start_sec']:.1f}s–{h['end_sec']:.1f}s", h["tag"], h["description"]]
            for h in hits
        ]
        gallery = [(h["keyframe_path"], f"ep#{h['episode_id']} {h['start_sec']:.1f}s ({h['similarity']:.2f})")
                   for h in hits if h.get("keyframe_path") and os.path.exists(h["keyframe_path"])]
        manifest = cross_episode.build_cross_episode_manifest(query.strip(), anime_name=anime, n_clips=min(10, max(4, len(hits))))
        return rows, gallery, json.dumps(manifest, indent=2)
    except Exception as e:
        return [[str(e), "-", "-", "-", "-", "-"]], [], "{}"


def on_cross_render(manifest_json: str, fmt: str, fps: int, use_nvenc: bool, progress=gr.Progress()):
    try:
        manifest = json.loads(manifest_json)
    except Exception as e:
        return None, f"Invalid manifest JSON: {e}"
    w, h = (1080, 1920) if "9:16" in fmt else (1080, 1140)
    def cb(frac, msg):
        progress(frac, desc=msg)
    try:
        res = cross_episode.render_cross_episode(
            manifest, width=w, height=h, fps=int(fps), use_nvenc=bool(use_nvenc), progress_cb=cb
        )
        return res["output_path"], f"Rendered & verified `{Path(res['output_path']).name}` ({res['clips_used']} clips, {res['size_mb']} MB, {res['duration_sec']}s)."
    except Exception as e:
        return None, f"Cross-episode render failed: {e}"
def on_custom_analyze(selected_vid, uploaded_vid, ws, wd, run_w, progress=gr.Progress()):
    vp = uploaded_vid or (str(eng.RAW_DIR / selected_vid) if selected_vid else None)
    if not vp:
        return "No video selected.", ""
    progress(0.2, desc="Scanning audio peaks...")
    peaks = eng.scan_audio_peaks(vp)
    txt = ""
    if run_w:
        progress(0.6, desc="Running Whisper (tiny)...")
        txt = eng.transcribe_slice(vp, float(ws), float(wd), model_name="tiny")
    return peaks, txt


def on_custom_plan(selected_vid, uploaded_vid, model_name, notes, peaks, transcript, end_card, wm, beat_sec, progress=gr.Progress()):
    vp = uploaded_vid or (str(eng.RAW_DIR / selected_vid) if selected_vid else None)
    if not vp:
        return json.dumps(eng.default_plan(end_card=end_card), indent=2), "No video selected — loaded starter plan."
    info = eng.probe_video(vp)
    progress(0.25, desc=f"Planning with Ollama ({model_name})...")
    try:
        plan = eng.generate_edit_plan(model_name, notes, info["duration"], peaks, transcript, end_card or "EDIT", wm or "", float(beat_sec))
        return json.dumps(plan, indent=2), f"Generated plan using **{model_name}**."
    except Exception as e:
        return json.dumps(eng.default_plan(info["duration"], end_card), indent=2), f"Ollama error ({e}) — kept starter plan."


def on_custom_render(selected_vid, uploaded_vid, sel_mus, up_mus, plan_json, fmt, fps, crop_pct, use_nvenc, progress=gr.Progress()):
    vp = uploaded_vid or (str(eng.RAW_DIR / selected_vid) if selected_vid else None)
    if not vp:
        return None, "Please select or upload a raw video."
    try:
        plan = json.loads(plan_json)
    except Exception as e:
        return None, f"Invalid JSON: {e}"
    mp = _resolve_music(sel_mus, up_mus)
    w, h = (1080, 1920) if "9:16" in fmt else (1080, 1140)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = str(eng.EXPORT_DIR / f"custom_{Path(vp).stem[:20].replace(' ', '_')}_{ts}.mp4")

    def cb(frac, msg):
        progress(frac, desc=msg)

    try:
        eng.render_reel(vp, plan, out_file, mp, w, h, int(fps), bool(use_nvenc), int(crop_pct), progress_cb=cb)
        ok, rdur, rbytes, issues = archive.verify_reel(out_file)
        db.record_reel("custom", "custom", "custom_edit", out_file, rdur, rbytes, json.dumps(plan), ok)
        issue_note = f" | issues: {issues}" if issues else ""
        return out_file, f"Exported `{Path(out_file).name}` ({rbytes / 1e6:.2f} MB, verified={ok}{issue_note})."
    except Exception as e:
        return None, f"Render failed: {e}"


# ---------------------------------------------------------------------------
# UI Definition
# ---------------------------------------------------------------------------
CUSTOM_CSS = ".gradio-container { max-width: 1380px !important; }"

init_models = eng.list_ollama_models()
init_model = "qwen2.5:7b" if "qwen2.5:7b" in init_models else (init_models[0] if init_models else "")
init_eps = _episode_choices()
init_vids = _list_raw_videos()
init_mus = _list_music_files()

with gr.Blocks(title="AI-Powered AMV Generation Engine") as demo:
    gr.Markdown(
        "# AI-Powered AMV Generation Engine\n"
        "`Input → Understand → Discover → Select → Edit → Render → Archive` (Local Ollama + Whisper + FFmpeg NVENC)"
    )
    stats_banner = gr.Markdown(_stats_md())

    with gr.Tabs():
        # --- TAB 1: Ingest & Library ---
        with gr.Tab("1. Ingest & Library"):
            with gr.Row():
                inc_legacy = gr.Checkbox(label="Include legacy `raw videos/`", value=True)
                scan_btn = gr.Button("Scan Input Folders", variant="primary")
                thr_in = gr.Slider(label="Scene Cut Threshold", minimum=0.15, maximum=0.55, value=0.30, step=0.05)
                force_chk = gr.Checkbox(label="Force Re-analyze", value=False)
                ana_wh_chk = gr.Checkbox(label="Full Whisper Transcript", value=False)
                ana_vis_chk = gr.Checkbox(label="Vision Captions (if VL model installed)", value=False)
                analyze_btn = gr.Button("Analyze Unanalyzed", variant="secondary")
                embed_btn = gr.Button("Embed Scenes (nomic-embed-text)", variant="secondary")
            ingest_msg = gr.Markdown("")
            ep_table = gr.Dataframe(
                headers=["ID", "Status", "Anime", "Title", "Duration", "Scenes"],
                value=_episodes_table(),
                interactive=False,
            )
            with gr.Row():
                arch_ep = gr.Dropdown(label="Archive Episode Source → `processed_sources/`", choices=init_eps, value=init_eps[0] if init_eps else None, scale=3)
                arch_btn = gr.Button("Archive Selected Source", variant="stop", scale=1)

        # --- TAB 2: Auto Generate (Episode-Level) ---
        with gr.Tab("2. Auto Generate"):
            with gr.Row():
                with gr.Column(scale=1):
                    gen_ep = gr.Dropdown(label="Analyzed Episode", choices=init_eps, value=init_eps[0] if init_eps else None)
                    gen_cat = gr.Radio(label="Edit Category", choices=list(planner.CATEGORIES.keys()), value="dialogue_hook")
                    gen_ollama = gr.Checkbox(label="Refine Plan with Local Ollama", value=False)
                    gen_model = gr.Dropdown(label="Ollama Model", choices=init_models, value=init_model)
                    gen_mus = gr.Dropdown(label="Music Track (`music/`)", choices=init_mus, value=init_mus[0])
                    gen_mus_up = gr.File(label="Or Upload Music", file_types=["audio"])
                    gen_fmt = gr.Radio(label="Format", choices=["9:16 Reels / Shorts (1080×1920)", "Near-Square Feed (1080×1140)"], value="9:16 Reels / Shorts (1080×1920)")
                    gen_fps = gr.Dropdown(label="FPS", choices=[60, 30], value=60)
                    gen_render_chk = gr.Checkbox(label="Render MP4 Now (NVENC)", value=False)
                    gen_btn = gr.Button("Generate Episode Reel", variant="primary", size="lg")
                with gr.Column(scale=2):
                    gen_msg = gr.Markdown("")
                    gen_plan = gr.Code(label="Generated Edit Plan JSON", language="json", lines=14)
                    gen_video = gr.Video(label="Rendered Reel Preview")

        # --- TAB 3: Cross-Episode Search ---
        with gr.Tab("3. Cross-Episode Search"):
            with gr.Row():
                src_q = gr.Textbox(label="Describe the vibe/scenes", placeholder="e.g. dark dramatic fast cut action fight climax", scale=3)
                src_anime = gr.Textbox(label="Filter Anime (optional)", placeholder="leave blank for all", scale=1)
                src_k = gr.Slider(label="Top K", minimum=4, maximum=24, value=10, step=1, scale=1)
                src_btn = gr.Button("Search Library", variant="primary", scale=1)
            src_table = gr.Dataframe(headers=["Similarity", "Ep ID", "Anime", "Time", "Tag", "Description"], interactive=False)
            src_gallery = gr.Gallery(label="Matched Scene Keyframes", columns=5, height=260)
            src_manifest = gr.Code(label="Cross-Episode Montage Manifest (JSON)", language="json", lines=12)
            with gr.Row():
                x_fmt = gr.Radio(label="Format", choices=["9:16 Reels / Shorts (1080×1920)", "Near-Square Feed (1080×1140)"], value="9:16 Reels / Shorts (1080×1920)")
                x_fps = gr.Dropdown(label="FPS", choices=[60, 30], value=60)
                x_nvenc = gr.Checkbox(label="Use NVENC", value=NVENC_AVAILABLE)
                x_render_btn = gr.Button("Render Cross-Episode Compilation", variant="primary")
            x_msg = gr.Markdown("")
            x_video = gr.Video(label="Cross-Episode Compilation Preview")

        # --- TAB 4: Custom Editor ---
        with gr.Tab("4. Custom Editor"):
            with gr.Row():
                with gr.Column(scale=1):
                    c_vid = gr.Dropdown(label="Raw Video (`raw videos/`)", choices=init_vids, value=init_vids[0] if init_vids else None)
                    c_vid_up = gr.File(label="Or Upload Video", file_types=["video"])
                    c_mus = gr.Dropdown(label="Music Track (`music/`)", choices=init_mus, value=init_mus[0])
                    c_mus_up = gr.File(label="Or Upload Music", file_types=["audio"])
                    c_model = gr.Dropdown(label="Ollama Model", choices=init_models, value=init_model)
                    c_fmt = gr.Radio(label="Format", choices=["9:16 Reels / Shorts (1080×1920)", "Near-Square Feed (1080×1140)"], value="9:16 Reels / Shorts (1080×1920)")
                    with gr.Row():
                        c_fps = gr.Dropdown(label="FPS", choices=[60, 30], value=60)
                        c_beat = gr.Number(label="Beat Sec", value=0.60, minimum=0.25, maximum=1.20, step=0.05)
                    with gr.Row():
                        c_wm = gr.Textbox(label="Watermark", value="HEAVY KNIGHT")
                        c_ec = gr.Textbox(label="End Card", value="ELYMAS")
                    c_crop = gr.Slider(label="Crop Bottom %", minimum=0, maximum=30, value=23, step=1)
                    c_nvenc = gr.Checkbox(label="Use RTX 3050 NVENC", value=NVENC_AVAILABLE)
                with gr.Column(scale=2):
                    with gr.Row():
                        c_ws = gr.Number(label="Whisper Start (s)", value=645, minimum=0)
                        c_wd = gr.Number(label="Whisper Len (s)", value=35, minimum=5, maximum=180)
                        c_wen = gr.Checkbox(label="Run Whisper", value=False)
                        c_abtn = gr.Button("Analyze Audio Peaks")
                    with gr.Accordion("Audio Peaks & Transcript", open=False):
                        c_peaks = gr.Textbox(label="Peaks", lines=6)
                        c_tr = gr.Textbox(label="Transcript", lines=4)
                    c_notes = gr.Textbox(label="Creative Direction", lines=2)
                    c_pbtn = gr.Button("Generate Edit Plan with Ollama", variant="primary")
                    c_pmsg = gr.Markdown("")
                    c_editor = gr.Code(label="Edit Plan JSON", language="json", value=json.dumps(eng.default_plan(), indent=2), lines=14)
                    c_rbtn = gr.Button("Render Custom Reel", variant="primary", size="lg")
                    c_rmsg = gr.Markdown("")
                    c_out = gr.Video(label="Preview")

        # --- TAB 5: Exports & Logs ---
        with gr.Tab("5. Exports & Logs"):
            ref_exp_btn = gr.Button("Refresh Exports & Logs")
            reels_df = gr.Dataframe(
                headers=["ID", "Scope", "Anime", "Ep", "Category", "Duration", "Size", "Verified", "Path"],
                value=_reels_table(),
                interactive=False,
            )
            log_box = gr.Textbox(label="logs/engine.log (latest 80 lines)", value=_tail_log(), lines=18, interactive=False)

    # Wiring
    scan_btn.click(on_scan_and_refresh, inputs=[inc_legacy], outputs=[stats_banner, ep_table, gen_ep, ingest_msg]).then(
        lambda: gr.update(choices=_episode_choices()), outputs=[arch_ep]
    )
    analyze_btn.click(on_analyze_all, inputs=[thr_in, force_chk, ana_wh_chk, ana_vis_chk], outputs=[stats_banner, ep_table, gen_ep, ingest_msg])
    embed_btn.click(on_embed_all, outputs=[stats_banner, ingest_msg])
    arch_btn.click(on_archive_ep, inputs=[arch_ep], outputs=[stats_banner, ep_table, ingest_msg])

    gen_btn.click(
        on_auto_generate,
        inputs=[gen_ep, gen_cat, gen_ollama, gen_model, gen_mus, gen_mus_up, gen_fmt, gen_fps, gen_render_chk],
        outputs=[gen_plan, gen_video, gen_msg],
    )

    src_btn.click(on_search, inputs=[src_q, src_anime, src_k], outputs=[src_table, src_gallery, src_manifest])
    x_render_btn.click(on_cross_render, inputs=[src_manifest, x_fmt, x_fps, x_nvenc], outputs=[x_video, x_msg])

    c_abtn.click(on_custom_analyze, inputs=[c_vid, c_vid_up, c_ws, c_wd, c_wen], outputs=[c_peaks, c_tr])
    c_pbtn.click(on_custom_plan, inputs=[c_vid, c_vid_up, c_model, c_notes, c_peaks, c_tr, c_ec, c_wm, c_beat], outputs=[c_editor, c_pmsg])
    c_rbtn.click(on_custom_render, inputs=[c_vid, c_vid_up, c_mus, c_mus_up, c_editor, c_fmt, c_fps, c_crop, c_nvenc], outputs=[c_out, c_rmsg])

    ref_exp_btn.click(lambda: (_stats_md(), _reels_table(), _tail_log()), outputs=[stats_banner, reels_df, log_box])

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        theme=gr.themes.Soft(primary_hue="violet", neutral_hue="slate"),
        css=CUSTOM_CSS,
    )
