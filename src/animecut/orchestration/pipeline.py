"""Stage-by-stage resumable orchestrator for AnimeCut projects."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from animecut.animation.motion import animate_shot_to_clip
from animecut.audio.engine import synthesize_shot_audio
from animecut.character.bible import approve_characters, generate_character_references
from animecut.character.state_engine import save_character_states, track_character_arcs
from animecut.consistency.verifier import verify_shot_consistency
from animecut.core.config import (
    OUTPUT_DIR,
    PROJECTS_DIR,
    ensure_workspace_dirs,
    get_logger,
    load_models_config,
    load_settings,
)
from animecut.ingestion.script_loader import ingest_script
from animecut.quality.qa import validate_output_video
from animecut.rendering.edl_renderer import build_edl, render_edl
from animecut.script_analysis.analyzer import analyze_script
from animecut.storage.db import ProjectDB
from animecut.storyboard.planner import build_storyboard
from animecut.templates.registry import list_templates, load_template
from animecut.visual_generation.generator import generate_shot_image

logger = get_logger("orchestrator")


def project_dir(project_id: str) -> Path:
    return PROJECTS_DIR / project_id


def open_project(project_id: str) -> tuple[Path, ProjectDB]:
    pdir = project_dir(project_id)
    if not (pdir / "project.db").exists():
        raise FileNotFoundError(f"Project '{project_id}' not found at {pdir}")
    return pdir, ProjectDB(pdir / "project.db")


def create_project(
    project_id: str,
    script_path: str | Path,
    template_id: str = "anime",
    style_mode: str = "single_style",
    music_path: str | None = None,
) -> dict[str, Any]:
    ensure_workspace_dirs()
    load_template(template_id)  # Validate template exists
    pdir = project_dir(project_id)
    pdir.mkdir(parents=True, exist_ok=True)
    db = ProjectDB(pdir / "project.db")

    script_info = ingest_script(script_path, pdir / "script")
    db.set_meta("project_id", project_id)
    db.set_meta("template_id", template_id)
    db.set_meta("style_mode", style_mode)
    db.set_meta("script", {k: v for k, v in script_info.items() if k != "text"})
    db.set_meta("music_path", music_path)
    db.set_stage("created", "done", f"Script {script_info['original_name']} ({script_info['word_count']} words)")
    return {"project_id": project_id, "template_id": template_id, "script_sha256": script_info["sha256"][:16]}


def run_analyze(project_id: str, use_ollama: bool = False) -> dict[str, Any]:
    pdir, db = open_project(project_id)
    script_meta = db.get_meta("script")
    text = Path(script_meta["stored_path"]).read_text(encoding="utf-8")
    models_cfg = load_models_config()
    llm_model = models_cfg.get("llm", {}).get("default_model", "qwen2.5:7b")

    res = analyze_script(text, use_ollama=use_ollama, model=llm_model)
    db.save_scenes([s.to_dict() for s in res["scenes"]])
    db.save_characters([c.to_dict() for c in res["characters"]])
    db.set_meta("cold_open_scene_id", res["cold_open_scene_id"])
    db.set_meta("script_coverage", res["coverage"])
    db.set_stage(
        "analyzed", "done",
        f"{len(res['scenes'])} scenes, {len(res['characters'])} characters, cold_open={res['cold_open_scene_id']}, "
        f"dialogue_preserved={res['coverage']['preserved_count']}/{res['coverage']['script_dialogue_count']}",
    )
    return {
        "scenes": len(res["scenes"]),
        "characters": len(res["characters"]),
        "cold_open_scene_id": res["cold_open_scene_id"],
        "coverage": res["coverage"],
        "llm_enriched": res["llm_enriched"],
    }


def run_characters(
    project_id: str,
    all_templates: bool = False,
    backend: str = "procedural",
    auto_approve: bool = False,
) -> dict[str, Any]:
    pdir, db = open_project(project_id)
    chars = db.get_characters()
    if not chars:
        raise RuntimeError("No characters found. Run 'animecut analyze' first.")
    tpl_id = db.get_meta("template_id", "anime")
    style_mode = db.get_meta("style_mode", "single_style")
    tpl_ids = list_templates() if (all_templates or style_mode == "multi_style") else [tpl_id]
    dcfg = load_models_config().get("image_generation", {}).get("diffusers", {})
    updated = generate_character_references(
        pdir, chars, tpl_ids, backend=backend, diffusers_cfg=dcfg, auto_approve=auto_approve
    )
    db.save_characters(updated)
    n_app = sum(1 for c in updated if c.get("approved"))
    db.set_stage("characters", "done", f"{len(updated)} character sheet(s), approved={n_app}/{len(updated)}, backend={backend}")
    return {"characters": len(updated), "approved": n_app, "styles": tpl_ids, "backend": backend}


def run_approve_characters(project_id: str, char_id: str | None = None) -> dict[str, Any]:
    pdir, db = open_project(project_id)
    chars = db.get_characters()
    updated = approve_characters(pdir, chars, char_id=char_id)
    db.save_characters(updated)
    n_app = sum(1 for c in updated if c.get("approved"))
    db.set_stage("characters_approved", "done" if n_app == len(updated) else "partial", f"{n_app}/{len(updated)} approved")
    return {"approved": n_app, "total": len(updated)}


def run_storyboard(project_id: str) -> dict[str, Any]:
    pdir, db = open_project(project_id)
    scenes = db.get_scenes()
    chars = db.get_characters()
    if not scenes:
        raise RuntimeError("No scenes found. Run 'animecut analyze' first.")
    tpl_id = db.get_meta("template_id", "anime")
    style_mode = db.get_meta("style_mode", "single_style")
    cold_open_id = db.get_meta("cold_open_scene_id")

    # Track persistent chronological character arcs & save character_states.json
    char_states = track_character_arcs(scenes, chars)
    save_character_states(pdir, char_states)

    shots = build_storyboard(
        scenes, chars, cold_open_id,
        template_id=tpl_id, style_mode=style_mode, character_states=char_states,
    )
    db.save_shots([s.to_dict() for s in shots])
    total_est = round(sum(s.duration_sec for s in shots), 2)
    unique_shot_types = sorted({s.shot_type for s in shots})
    (pdir / "storyboard.json").write_text(json.dumps([s.to_dict() for s in shots], indent=2), encoding="utf-8")
    db.set_stage("storyboard", "done", f"{len(shots)} shots, {len(unique_shot_types)} shot types, est={total_est}s")
    return {"shots": len(shots), "unique_shot_types": unique_shot_types, "estimated_duration_sec": total_est}


def run_generate(project_id: str, backend: str | None = None, require_approval: bool = True) -> dict[str, Any]:
    pdir, db = open_project(project_id)
    shots = db.get_shots()
    chars = db.get_characters()
    if not shots:
        raise RuntimeError("No storyboard shots found. Run 'animecut storyboard' first.")
    if require_approval and chars:
        unapproved = [c["char_id"] for c in chars if not c.get("approved")]
        if unapproved:
            raise RuntimeError(
                f"Unapproved character design(s): {unapproved}. "
                f"Review canonical sheets in projects/{project_id}/characters/ and run 'python cli.py approve {project_id}'."
            )
    models_cfg = load_models_config()
    img_cfg = models_cfg.get("image_generation", {})
    chosen_backend = backend or img_cfg.get("default_backend", "procedural")
    tts_cfg = models_cfg.get("tts", {})

    char_states_path = pdir / "character_states.json"
    char_states = json.loads(char_states_path.read_text(encoding="utf-8")) if char_states_path.exists() else {}

    img_dir = pdir / "assets" / "images"
    aud_dir = pdir / "assets" / "audio"
    generated_imgs, generated_aud = 0, 0

    for sh in shots:
        out_img = img_dir / f"{sh['shot_id']}.png"
        gres = generate_shot_image(sh, chars, out_img, backend=chosen_backend, diffusers_cfg=img_cfg.get("diffusers"))
        sh["image_path"] = gres.image_path
        generated_imgs += 1

        # Consistency check & continuity log
        ver = verify_shot_consistency(sh, chars)
        sh["consistency_score"] = ver["score"]
        sh["approved"] = ver["approved"]
        for cid in sh.get("character_ids", []):
            db.log_continuity(
                cid, sh["shot_id"], ver["score"], ver["status"],
                f"{ver['notes']} | cond={gres.conditioned} cached={gres.cached} tok={gres.token_count}",
            )

        # Resolve current character arc state for dialogue performance synthesis
        spk = sh.get("dialogue_speaker")
        st_for_spk = None
        if spk and spk in char_states:
            st_for_spk = next((x for x in char_states[spk] if x["scene_id"] == sh["scene_id"]), None)

        # Local voiceover / audio caching (fingerprint-invalidated on emotion/line change)
        out_wav = aud_dir / f"{sh['shot_id']}.wav"
        wav_path, actual_dur = synthesize_shot_audio(sh, chars, out_wav, tts_cfg=tts_cfg, character_state=st_for_spk)
        sh["audio_path"] = str(wav_path)
        sh["duration_sec"] = actual_dur
        generated_aud += 1
        # Checkpoint each shot immediately so interrupted runs never lose completed work
        db.save_shots([sh])

    db.set_stage("generated", "done", f"{generated_imgs} images ({chosen_backend}), {generated_aud} audio clips")
    return {"images": generated_imgs, "audio": generated_aud, "backend": chosen_backend}


def run_render(project_id: str, width: int | None = None, height: int | None = None, fps: int | None = None) -> dict[str, Any]:
    pdir, db = open_project(project_id)
    shots = db.get_shots()
    if not shots:
        raise RuntimeError("No shots found. Run 'animecut generate' first.")
    settings = load_settings()
    rcfg = settings.get("rendering", {})
    w = width or int(rcfg.get("width", 1080))
    h = height or int(rcfg.get("height", 1920))
    f = fps or int(rcfg.get("fps", 30))
    use_nvenc = bool(settings.get("hardware", {}).get("prefer_nvenc", True))
    burn_caps = bool(rcfg.get("burn_captions", True))

    clips_dir = pdir / "assets" / "clips"
    for sh in shots:
        clip_out = clips_dir / f"{sh['shot_id']}.mp4"
        animate_shot_to_clip(sh, clip_out, width=w, height=h, fps=f, burn_captions=burn_caps, use_nvenc=use_nvenc)
        sh["clip_path"] = str(clip_out)
    db.save_shots(shots)

    edl = build_edl(
        project_id=project_id,
        template_id=db.get_meta("template_id", "anime"),
        style_mode=db.get_meta("style_mode", "single_style"),
        shots=shots,
        width=w,
        height=h,
        fps=f,
        music_path=db.get_meta("music_path"),
    )
    final_mp4 = pdir / "render" / f"{project_id}.mp4"
    render_edl(edl, final_mp4, edl_json_path=pdir / "edl.json", target_lufs=float(rcfg.get("target_lufs", -14.0)))
    qa = validate_output_video(final_mp4, expected_min_dur=max(1.0, edl.total_duration_sec * 0.8))
    db.set_meta("last_render", qa)
    db.set_stage("rendered", "done" if qa["ok"] else "failed", json.dumps(qa))
    return qa


def run_export(project_id: str) -> dict[str, Any]:
    pdir, db = open_project(project_id)
    src = pdir / "render" / f"{project_id}.mp4"
    if not src.exists():
        raise FileNotFoundError(f"Rendered video not found at {src}. Run 'animecut render' first.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = OUTPUT_DIR / f"{project_id}.mp4"
    shutil.copy2(src, dest)
    db.set_stage("exported", "done", str(dest))
    return {"exported_path": str(dest), "size_mb": round(dest.stat().st_size / 1e6, 2)}


def run_resume(project_id: str, backend: str | None = None, use_ollama: bool = False) -> dict[str, Any]:
    _, db = open_project(project_id)
    stages = db.get_stages()
    report: dict[str, Any] = {}
    if stages.get("analyzed", {}).get("status") != "done":
        report["analyze"] = run_analyze(project_id, use_ollama=use_ollama)
    if stages.get("characters", {}).get("status") != "done":
        report["characters"] = run_characters(project_id)
    if stages.get("storyboard", {}).get("status") != "done":
        report["storyboard"] = run_storyboard(project_id)
    if stages.get("generated", {}).get("status") != "done":
        report["generate"] = run_generate(project_id, backend=backend)
    if stages.get("rendered", {}).get("status") != "done":
        report["render"] = run_render(project_id)
    if stages.get("exported", {}).get("status") != "done":
        report["export"] = run_export(project_id)
    return report


def get_status(project_id: str) -> dict[str, Any]:
    pdir, db = open_project(project_id)
    return {
        "project_id": project_id,
        "template_id": db.get_meta("template_id"),
        "style_mode": db.get_meta("style_mode"),
        "cold_open_scene_id": db.get_meta("cold_open_scene_id"),
        "stages": db.get_stages(),
        "counts": {
            "scenes": len(db.get_scenes()),
            "characters": len(db.get_characters()),
            "shots": len(db.get_shots()),
        },
        "last_render": db.get_meta("last_render"),
    }
