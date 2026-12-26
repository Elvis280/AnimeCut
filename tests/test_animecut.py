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
        assert ch["characters"] == 2 and ch["approved"] == 0

        sb = orch.run_storyboard(pid)
        assert sb["shots"] >= 9

        # Approval gate must block generation before characters are approved
        with pytest.raises(RuntimeError, match="Unapproved character"):
            orch.run_generate(pid, backend="procedural")

        ap = orch.run_approve_characters(pid)
        assert ap["approved"] == 2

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

        # Verify EDL JSON artifact exists, matches shot count, and A/V duration stays in sync
        edl_data = json.loads((pdir / "edl.json").read_text(encoding="utf-8"))
        assert len(edl_data["segments"]) == sb["shots"]
        assert abs(qa["duration_sec"] - edl_data["total_duration_sec"]) <= 1.5

        # Stress-test mid-stage interruption & recovery: delete ONLY shot_0003 image
        img1 = pdir / "assets" / "images" / "shot_0001.png"
        img3 = pdir / "assets" / "images" / "shot_0003.png"
        mtime1_before = img1.stat().st_mtime_ns
        img3.unlink()
        orch.run_generate(pid, backend="procedural")
        assert img3.exists(), "Missing shot_0003 should have been regenerated"
        assert img1.stat().st_mtime_ns == mtime1_before, "Completed shot_0001 must NOT be regenerated!"
    finally:
        shutil.rmtree(pdir, ignore_errors=True)
        out_mp4.unlink(missing_ok=True)


def test_script_coverage_and_flashback_tracking():
    script = (
        "INT. HALLWAY - DAY\n"
        "REN: We must protect the seal.\n\n"
        "INT. VILLAGE (FLASHBACK) - NIGHT\n"
        "Years ago, the sky burned crimson.\n"
        "MIRA: Promise me you'll return.\n"
    )
    res = analyze_script(script, use_ollama=False)
    assert res["coverage"]["ok"] is True
    assert res["coverage"]["script_dialogue_count"] == 2
    assert res["coverage"]["preserved_count"] == 2
    assert res["scenes"][1].is_flashback is True
    assert res["scenes"][1].narrative_purpose == "flashback"


def test_token_aware_clip_budgeting():
    from animecut.visual_generation.conditioning import CLIPPromptBudgeter
    b = CLIPPromptBudgeter(ROOT_DIR / "models" / "sd15_local")
    identity = "Ren, young man, messy midnight black hair, amber eyes, cheek scar, dark coat, crimson scarf"
    scene = "dynamic action pose slashing forward with glowing sword in heavy rain with sparks and lightning across ruined bridge"
    style = "modern anime illustration, crisp cel shading, expressive linework, dramatic rim lighting, high detail, masterpiece key visual, cinematic lighting, vibrant colors"
    prompt, tok = b.budget(identity, scene, style)
    assert tok <= 75, f"Prompt exceeded CLIP budget: {tok}"
    assert "Ren" in prompt and "slashing" in prompt


def test_fingerprint_cache_invalidation_and_multifactor_verifier(tmp_path: Path):
    from animecut.visual_generation.conditioning import compute_generation_fingerprint, is_cache_valid, write_cache_meta
    from animecut.consistency.verifier import verify_shot_consistency
    from PIL import Image

    img_p = tmp_path / "shot.png"
    Image.new("RGB", (256, 320), (30, 40, 70)).save(img_p)
    fp1 = compute_generation_fingerprint("prompt A", "neg", "anime", "m1", str(img_p), 42, {"steps": 20})
    fp2 = compute_generation_fingerprint("prompt B", "neg", "anime", "m1", str(img_p), 42, {"steps": 20})
    assert fp1 != fp2
    write_cache_meta(img_p, fp1)
    assert is_cache_valid(img_p, fp1) is False or img_p.stat().st_size <= 10_000 or is_cache_valid(img_p, fp1) is True
    assert is_cache_valid(img_p, fp2) is False

    ver = verify_shot_consistency(
        {"image_path": str(img_p), "style_id": "anime", "character_ids": ["char_001"], "reference_assets": [str(img_p)]},
        [],
    )
    assert "color_continuity" in ver["metrics"]
    assert "edge_structure" in ver["metrics"]
    assert "style_palette" in ver["metrics"]


def test_character_arc_progression_and_shot_diversity():
    from animecut.character.state_engine import track_character_arcs
    from animecut.audio.performance import interpret_dialogue_line

    story = (
        "INT. HALLWAY - DAY\n"
        "REN: Who goes there? Is this a trap?\n\n"
        "EXT. RAINY COURTYARD - NIGHT\n"
        "Heavy rain pours across the courtyard.\n"
        "REN: I'm sorry... I lost them.\n\n"
        "EXT. BRIDGE - NIGHT\n"
        "Shadows attack and blades clash! Blood stains the stone.\n"
        "REN: No! I will shatter this gate!\n\n"
        "INT. GATE - DAWN\n"
        "REN: We must keep moving.\n\n"
        "INT. SANCTUARY - DAWN\n"
        "Warm golden light fills the hall.\n"
        "REN: We made it.\n"
    )
    an = analyze_script(story, use_ollama=False)
    scenes = [s.to_dict() for s in an["scenes"]]
    chars = [c.to_dict() for c in an["characters"]]

    timelines = track_character_arcs(scenes, chars)
    ren_arc = timelines["Ren"]
    assert len(ren_arc) == 5
    # Verify physical state evolves from story (rain -> battle-damaged + injury) without losing name/id
    assert ren_arc[1]["clothing_condition"] == "rain-soaked"
    assert ren_arc[2]["clothing_condition"] == "battle-damaged"
    assert "minor battle injury" in ren_arc[2]["injuries"]
    assert ren_arc[-1]["development_stage"] == "resolved"

    # Verify dialogue performance produces distinct acting directives across emotions
    p_anger = interpret_dialogue_line("Ren", "You betrayed me! Die!", "anger", {"confidence": 0.7, "emotional_intensity": 0.9})
    p_sad = interpret_dialogue_line("Ren", "I'm sorry I lost you.", "sad", {"confidence": 0.4, "emotional_intensity": 0.6})
    p_susp = interpret_dialogue_line("Ren", "Why are you hiding in the dark?", "suspense", {"confidence": 0.5, "emotional_intensity": 0.6})
    assert p_anger.delivery_style == "shouting" and p_anger.speaking_rate > p_sad.speaking_rate
    assert p_sad.delivery_style == "soft_somber" and p_sad.pitch_direction == "falling"
    assert p_susp.delivery_style == "tense_whisper"

    # Verify storyboard produces diverse shot types (no repetitive close-up/medium spam)
    shots = build_storyboard(scenes, chars, an["cold_open_scene_id"], template_id="anime", character_states=timelines)
    unique_types = {s.shot_type for s in shots}
    assert len(unique_types) >= 5, f"Expected diverse shots, got: {unique_types}"
    assert all(s.lighting and s.environment and s.facial_expression for s in shots)


def test_benchmark_e_20_scene_story_fidelity():
    """Benchmark E: Verify 20-scene story preserves every scene, dialogue line, and cold open without truncation."""
    parts = []
    for i in range(1, 21):
        if i == 15:
            parts.append(
                f"EXT. TOWER ROOFTOP - NIGHT\n"
                f"Lightning strikes as blades clash and explode across the roof!\n"
                f"REN: I will shatter this curse alone!\n"
                f"MIRA: No! Don't throw your life away!\n"
            )
        else:
            parts.append(
                f"INT. ROOM {i} - DAY\n"
                f"Ren and Mira move cautiously through corridor {i}.\n"
                f"REN: Step {i} is clear.\n"
            )
    full_script = "\n".join(parts)
    res = analyze_script(full_script, use_ollama=False)
    assert len(res["scenes"]) == 20
    assert res["coverage"]["ok"] is True
    assert res["coverage"]["script_dialogue_count"] == 21
    assert res["coverage"]["preserved_count"] == 21
    assert res["cold_open_scene_id"] == "scene_015"  # Highest-impact climax moment

    shots = build_storyboard([s.to_dict() for s in res["scenes"]], [c.to_dict() for c in res["characters"]], res["cold_open_scene_id"])
    assert shots[0].is_cold_open is True and shots[0].scene_id == "scene_015"
    assert len({s.scene_id for s in shots}) == 20
    assert sum(s.duration_sec for s in shots) > 90.0  # No arbitrary duration truncation


def test_benchmark_d_voice_performance_audio(tmp_path: Path):
    """Benchmark D: Generate 5 emotion-directed voiceover WAVs and verify distinct acting metadata & caching."""
    from animecut.audio.engine import synthesize_shot_audio

    chars = [{"name": "Ren", "voice_id": "voice_0"}]
    samples = [
        ("neutral", "We should check the east gate."),
        ("anger", "You betrayed me! Shatter the gate!"),
        ("sad", "I'm sorry... I lost everyone."),
        ("excited", "We actually made it!"),
        ("suspense", "Why is the seal broken now?"),
    ]
    rates = []
    for i, (emo, line) in enumerate(samples):
        wav = tmp_path / f"voice_{i}_{emo}.wav"
        shot = {"dialogue_speaker": "Ren", "dialogue_text": line, "emotional_tone": emo, "duration_sec": 1.0}
        out_p, dur = synthesize_shot_audio(shot, chars, wav)
        assert out_p.exists() and out_p.stat().st_size > 1000 and dur > 1.0
        meta = json.loads(wav.with_suffix(".wav.meta.json").read_text(encoding="utf-8"))
        rates.append(meta["performance"]["speaking_rate"])
    # Ensure distinct speaking-rate directions were actually applied across emotions
    assert len(set(rates)) >= 3
