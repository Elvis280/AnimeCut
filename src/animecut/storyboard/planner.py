"""Cinematic Storyboard Planner: 14 shot types, character-state awareness, cold open, NO duration cap."""

from __future__ import annotations

from typing import Any

from animecut.audio.performance import interpret_dialogue_line
from animecut.character.state_engine import get_character_state_for_scene
from animecut.core.models import StoryboardShot
from animecut.templates.registry import list_templates, load_template

# Diverse rotation pools so consecutive shots never repeat front-facing portraits
DIALOGUE_SHOT_ROTATION = [
    ("medium", "eye_level", "rule of thirds"),
    ("over_the_shoulder", "slightly_high", "depth framing over shoulder"),
    ("medium_close_up", "three_quarter", "off-center subject"),
    ("reaction", "eye_level", "tight reaction framing"),
    ("close_up", "low_dramatic", "asymmetric close framing"),
    ("pov", "eye_level", "subjective viewpoint"),
]

ACTION_SHOT_ROTATION = [
    ("action", "dutch_angle", "diagonal dynamic motion"),
    ("full_body", "low_dramatic", "sweeping heroic stance"),
    ("wide", "high_overview", "expansive battle staging"),
    ("extreme_close_up", "tight_insert", "impact eye/weapon focus"),
    ("silhouette", "backlit_low", "stark backlit silhouette"),
]

LIGHTING_BY_TOD = {
    "DAWN": "soft golden dawn rim light through mist",
    "DAY": "crisp natural daylight with soft bounce shadows",
    "DUSK": "warm amber sunset backlighting, long shadows",
    "NIGHT": "cold blue moonlight, stark high-contrast shadows",
}


def _estimate_dialogue_duration(text: str, speaking_rate: float = 1.0, p_before: float = 0.15, p_after: float = 0.25) -> float:
    words = len(text.split())
    base = words / max(1.8, 2.6 * speaking_rate)
    return round(max(2.0, base + p_before + p_after + 0.35), 2)


def _camera_for(template: dict[str, Any], emotional_tone: str, is_action: bool) -> str:
    prefs = template.get("camera_preferences", {})
    if is_action:
        return prefs.get("action", "whip_pan_zoom")
    return prefs.get(emotional_tone, prefs.get("dialogue", "slow_push_in"))


def _expression_for(emotion: str, confidence: float) -> str:
    if emotion in ("anger", "action"):
        return "fierce determined glare, furrowed brows"
    if emotion in ("sad", "emotional"):
        return "vulnerable glistening eyes, quiet sorrow"
    if emotion in ("fear", "suspense"):
        return "guarded tense expression, wide alert eyes" if confidence < 0.55 else "watchful narrowed eyes"
    if confidence >= 0.7:
        return "calm confident expression"
    return "natural understated expression"


def build_storyboard(
    scenes: list[dict[str, Any]],
    characters: list[dict[str, Any]],
    cold_open_scene_id: str | None,
    template_id: str = "anime",
    style_mode: str = "single_style",
    character_states: dict[str, list[dict[str, Any]]] | None = None,
) -> list[StoryboardShot]:
    """Generate a varied, character-state-aware storyboard preserving every scene & dialogue line."""
    char_by_name = {c["name"]: c for c in characters}
    available_templates = list_templates() or [template_id]
    shots: list[StoryboardShot] = []
    order = 0
    dlg_cursor = 0
    act_cursor = 0

    def _pick_style(scene_idx: int) -> str:
        if style_mode == "multi_style" and len(available_templates) > 1:
            return available_templates[scene_idx % len(available_templates)]
        return template_id

    def _refs_for(char_names: list[str], st_id: str) -> tuple[list[str], list[str]]:
        cids, refs = [], []
        for nm in char_names:
            c = char_by_name.get(nm)
            if not c:
                continue
            cids.append(c["char_id"])
            sr = c.get("style_refs", {}).get(st_id, {}).get("front")
            if sr:
                refs.append(sr)
        return cids, refs

    def _state_note(char_names: list[str], scene_id: str) -> tuple[float, str]:
        if not character_states or not char_names:
            return 0.5, ""
        st = get_character_state_for_scene(character_states, char_names[0], scene_id)
        if not st:
            return 0.5, ""
        return float(st.get("confidence", 0.5)), str(st.get("visual_state_note", ""))

    # 1. MANDATORY COLD OPEN (grounded strictly in a real high-impact scene from the script)
    if cold_open_scene_id:
        co_scene = next((s for s in scenes if s["scene_id"] == cold_open_scene_id), None)
        if co_scene:
            st_id = _pick_style(co_scene["order_index"])
            tpl = load_template(st_id)
            cids, refs = _refs_for(co_scene.get("characters", []), st_id)
            first_dlg = co_scene["dialogue"][0] if co_scene.get("dialogue") else None
            conf, vnote = _state_note(co_scene.get("characters", []), co_scene["scene_id"])
            perf = (
                interpret_dialogue_line(first_dlg["speaker"], first_dlg["text"], first_dlg.get("emotion", "suspense"))
                if first_dlg else None
            )
            lighting = LIGHTING_BY_TOD.get(co_scene.get("time_of_day", "NIGHT"), "dramatic backlit lighting")
            shots.append(
                StoryboardShot(
                    shot_id=f"shot_{order + 1:04d}",
                    scene_id=co_scene["scene_id"],
                    order_index=order,
                    shot_type="action" if co_scene.get("is_action") else "silhouette",
                    camera_angle="low_dramatic",
                    camera_movement=_camera_for(tpl, "suspense", bool(co_scene.get("is_action"))),
                    location=co_scene["location"],
                    characters=co_scene.get("characters", []),
                    character_ids=cids,
                    pose=f"dramatic mid-moment {vnote}".strip(),
                    emotional_tone=co_scene.get("emotional_tone", "suspense"),
                    facial_expression=_expression_for(co_scene.get("emotional_tone", "suspense"), conf),
                    environment=f"{co_scene['location']} ({co_scene['time_of_day']})",
                    foreground="atmospheric particles and motion streaks",
                    background=f"{co_scene['location']} silhouette depth",
                    lighting=lighting,
                    focal_point="protagonist tension",
                    composition="high-drama cold open asymmetric frame",
                    visual_description=f"COLD OPEN TEASER: {co_scene['raw_text'][:180]}",
                    dialogue_speaker=perf.speaker if perf else None,
                    dialogue_text=perf.text if perf else None,
                    duration_sec=_estimate_dialogue_duration(perf.text, perf.speaking_rate, perf.pause_before_sec, perf.pause_after_sec) if perf else 3.0,
                    style_id=st_id,
                    transition=tpl.get("transition_preferences", {}).get("cold_open", "flash_rewind"),
                    is_cold_open=True,
                    reference_assets=refs,
                )
            )
            order += 1

    # 2. COMPLETE CHRONOLOGICAL STORY (NO duration cap; rich varied shot grammar)
    for s_idx, sc in enumerate(scenes):
        st_id = _pick_style(s_idx)
        tpl = load_template(st_id)
        tr_pref = tpl.get("transition_preferences", {})
        cids, refs = _refs_for(sc.get("characters", []), st_id)
        lighting = LIGHTING_BY_TOD.get(sc.get("time_of_day", "DAY"), "cinematic natural light")
        est_type = "extreme_wide" if s_idx == 0 else ("environmental_insert" if sc.get("is_flashback") else "establishing")

        shots.append(
            StoryboardShot(
                shot_id=f"shot_{order + 1:04d}",
                scene_id=sc["scene_id"],
                order_index=order,
                shot_type=est_type,
                camera_angle="wide_cinematic",
                camera_movement=_camera_for(tpl, "establishing", False),
                location=sc["location"],
                characters=sc.get("characters", []),
                character_ids=cids,
                pose="environmental staging",
                emotional_tone=sc.get("emotional_tone", "neutral"),
                facial_expression="neutral",
                environment=f"{sc['location']} ({sc['time_of_day']})",
                foreground="layered atmospheric framing",
                background=sc["location"],
                lighting=lighting,
                focal_point="setting and atmosphere",
                composition="expansive cinematic wide framing",
                visual_description=f"{sc['title']}: {sc['raw_text'][:160]}",
                duration_sec=2.6 if not sc.get("is_action") else 2.2,
                style_id=st_id,
                transition=tr_pref.get("action" if sc.get("is_action") else "default", "crossfade"),
                reference_assets=refs,
            )
        )
        order += 1

        dlg_list = sc.get("dialogue", [])
        if dlg_list:
            for dl in dlg_list:
                sp_cids, sp_refs = _refs_for([dl["speaker"]], st_id)
                sp_state = get_character_state_for_scene(character_states, dl["speaker"], sc["scene_id"]) if character_states else None
                perf = interpret_dialogue_line(dl["speaker"], dl["text"], dl.get("emotion", "neutral"), sp_state)
                conf = float((sp_state or {}).get("confidence", 0.5))
                vnote = str((sp_state or {}).get("visual_state_note", ""))

                if perf.emotion in ("anger", "action") or perf.delivery_style == "shouting":
                    stype, angle, comp = ACTION_SHOT_ROTATION[act_cursor % len(ACTION_SHOT_ROTATION)]
                    act_cursor += 1
                else:
                    stype, angle, comp = DIALOGUE_SHOT_ROTATION[dlg_cursor % len(DIALOGUE_SHOT_ROTATION)]
                    dlg_cursor += 1

                shots.append(
                    StoryboardShot(
                        shot_id=f"shot_{order + 1:04d}",
                        scene_id=sc["scene_id"],
                        order_index=order,
                        shot_type=stype,
                        camera_angle=angle,
                        camera_movement=_camera_for(tpl, perf.emotion, perf.delivery_style == "shouting"),
                        location=sc["location"],
                        characters=[dl["speaker"]],
                        character_ids=sp_cids,
                        pose=f"{perf.delivery_style} stance {vnote}".strip(),
                        emotional_tone=perf.emotion,
                        facial_expression=_expression_for(perf.emotion, conf),
                        environment=f"{sc['location']} ({sc['time_of_day']})",
                        foreground="soft out-of-focus foreground element" if stype in ("over_the_shoulder", "medium_close_up") else "",
                        background=sc["location"],
                        lighting=lighting,
                        focal_point=f"{dl['speaker']} expression",
                        composition=comp,
                        visual_description=f"{dl['speaker']} in {sc['location']}: {dl['text'][:160]}",
                        dialogue_speaker=perf.speaker,
                        dialogue_text=perf.text,
                        duration_sec=_estimate_dialogue_duration(perf.text, perf.speaking_rate, perf.pause_before_sec, perf.pause_after_sec),
                        style_id=st_id,
                        transition=tr_pref.get("action" if perf.delivery_style == "shouting" else "default", "crossfade"),
                        reference_assets=sp_refs,
                    )
                )
                order += 1
        else:
            stype, angle, comp = ACTION_SHOT_ROTATION[act_cursor % len(ACTION_SHOT_ROTATION)] if sc.get("is_action") else ("reaction", "eye_level", "quiet negative space")
            if sc.get("is_action"):
                act_cursor += 1
            conf, vnote = _state_note(sc.get("characters", []), sc["scene_id"])
            shots.append(
                StoryboardShot(
                    shot_id=f"shot_{order + 1:04d}",
                    scene_id=sc["scene_id"],
                    order_index=order,
                    shot_type=stype,
                    camera_angle=angle,
                    camera_movement=_camera_for(tpl, sc.get("emotional_tone", "neutral"), bool(sc.get("is_action"))),
                    location=sc["location"],
                    characters=sc.get("characters", []),
                    character_ids=cids,
                    pose=f"dynamic motion {vnote}".strip() if sc.get("is_action") else "contemplative hold",
                    emotional_tone=sc.get("emotional_tone", "neutral"),
                    facial_expression=_expression_for(sc.get("emotional_tone", "neutral"), conf),
                    environment=f"{sc['location']} ({sc['time_of_day']})",
                    lighting=lighting,
                    focal_point="action focus" if sc.get("is_action") else "emotional mood",
                    composition=comp,
                    visual_description=sc["raw_text"][:180],
                    duration_sec=3.0 if not sc.get("is_action") else 2.5,
                    style_id=st_id,
                    transition=tr_pref.get("action" if sc.get("is_action") else "default", "crossfade"),
                    reference_assets=refs,
                )
            )
            order += 1

    return shots
