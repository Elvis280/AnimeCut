"""End-to-end & unit tests for AnimeCut v2 (Motion-Comic Generation & Template Engine)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from animecut.character.bible import generate_character_references
from animecut.core.config import ROOT_DIR
from animecut.orchestration import pipeline as orch
from animecut.script_analysis.analyzer import analyze_script
from animecut.storyboard.planner import build_storyboard
from animecut.templates.registry import compose_prompt, list_templates, load_template

SAMPLE_SCRIPT = ROOT_DIR / "tests" / "sample_script.txt"


def test_templates_all_four_loadable():
    tpls = list_templates()
    for req in ("anime", "graphic_noir", "risograph", "super_flat"):
        assert req in tpls
        data = load_template(req)
        pos, neg = compose_prompt(data, "rainy rooftop", "Ren, black hair")
        assert "Ren, black hair" in pos
        assert "rainy rooftop" in pos
        assert isinstance(neg, str) and len(neg) > 5


def test_script_analysis_and_cold_open():
    text = SAMPLE_SCRIPT.read_text(encoding="utf-8")
    res = analyze_script(text, use_ollama=False)
    scenes = res["scenes"]
    chars = res["characters"]
    assert len(scenes) == 3
    assert {c.name for c in chars} == {"Ren", "Mira"}
    # Cold open must pick the real high-intensity climax (scene_002), not scene_001 exposition
    assert res["cold_open_scene_id"] == "scene_002"
    assert scenes[1].is_climax is True


def test_storyboard_preserves_all_scenes_and_cold_open(tmp_path: Path):
    text = SAMPLE_SCRIPT.read_text(encoding="utf-8")
    res = analyze_script(text, use_ollama=False)
    char_dicts = generate_character_references(
        tmp_path, [c.to_dict() for c in res["characters"]], ["anime", "graphic_noir"]
    )
    # Check immutable identity JSON + canonical sheet + style-specific refs persisted
    assert (tmp_path / "characters" / "char_001" / "identity.json").exists()
    assert (tmp_path / "characters" / "char_001" / "canonical" / "character_sheet.png").exists()
    assert (tmp_path / "characters" / "char_001" / "styles" / "graphic_noir" / "front.png").exists()

    shots = build_storyboard(
        [s.to_dict() for s in res["scenes"]],
        char_dicts,
        res["cold_open_scene_id"],
        template_id="anime",
        style_mode="single_style",
    )
    assert shots[0].is_cold_open is True
    assert shots[0].scene_id == "scene_002"
    represented_scenes = {s.scene_id for s in shots}
    assert represented_scenes == {"scene_001", "scene_002", "scene_003"}
    assert sum(1 for s in shots if s.dialogue_text) >= 6


def test_end_to_end_pipeline_and_resume():
    pid = "_pytest_sample_e2e"
    pdir = ROOT_DIR / "projects" / pid
    out_mp4 = ROOT_DIR / "output" / f"{pid}.mp4"
    # Clean any prior test run
    import shutil
    shutil.rmtree(pdir, ignore_errors=True)
    out_mp4.unlink(missing_ok=True)

    try:
        orch.create_project(pid, SAMPLE_SCRIPT, template_id="graphic_noir", style_mode="single_style")
        an = orch.run_analyze(pid, use_ollama=False)
        assert an["scenes"] == 3 and an["characters"] == 2

        ch = orch.run_characters(pid, all_templates=False)
        assert ch["characters"] == 2

        sb = orch.run_storyboard(pid)
        assert sb["shots"] >= 9

        gen = orch.run_generate(pid, backend="procedural")
        assert gen["images"] == sb["shots"] and gen["audio"] == sb["shots"]

        # Verify render produces valid MP4 with video + audio + no excessive black frames
        qa = orch.run_render(pid, width=540, height=960, fps=24)
        assert qa["ok"] is True, f"QA failed: {qa}"
        assert qa["duration_sec"] > 10.0

        ex = orch.run_export(pid)
        assert Path(ex["exported_path"]).exists()

        # Verify resume is a clean no-op when all stages are complete
        resumed = orch.run_resume(pid)
        assert resumed == {}

        # Verify EDL JSON artifact exists and matches shot count
        edl_data = json.loads((pdir / "edl.json").read_text(encoding="utf-8"))
        assert len(edl_data["segments"]) == sb["shots"]
    finally:
        shutil.rmtree(pdir, ignore_errors=True)
        out_mp4.unlink(missing_ok=True)
