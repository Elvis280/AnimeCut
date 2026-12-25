"""Storyboard & Shot Planning Engine with mandatory Cold-Open and NO fixed video duration limit."""

from __future__ import annotations

from typing import Any

from animecut.core.models import StoryboardShot
from animecut.templates.registry import list_templates, load_template


def _estimate_dialogue_duration(text: str) -> float:
    """Natural reading/speaking pace: ~2.6 words/sec, clamped cleanly."""
    words = len(text.split())
    return round(max(2.0, words / 2.6 + 0.6), 2)


def _camera_for(template: dict[str, Any], emotional_tone: str, is_action: bool) -> str:
    prefs = template.get("camera_preferences", {})
    if is_action:
        return prefs.get("action", "whip_pan_zoom")
    return prefs.get(emotional_tone, prefs.get("dialogue", "slow_push_in"))


def build_storyboard(
    scenes: list[dict[str, Any]],
    characters: list[dict[str, Any]],
    cold_open_scene_id: str | None,
    template_id: str = "anime",
    style_mode: str = "single_style",
) -> list[StoryboardShot]:
    """Generate a complete shot-by-shot storyboard preserving every scene & dialogue line."""
    char_by_name = {c["name"]: c for c in characters}
    available_templates = list_templates() or [template_id]
    shots: list[StoryboardShot] = []
    order = 0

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

    # 1. MANDATORY COLD OPEN (grounded strictly in a real high-impact scene from the script)
    if cold_open_scene_id:
        co_scene = next((s for s in scenes if s["scene_id"] == cold_open_scene_id), None)
        if co_scene:
            st_id = _pick_style(co_scene["order_index"])
            tpl = load_template(st_id)
            cids, refs = _refs_for(co_scene.get("characters", []), st_id)
            first_dlg = co_scene["dialogue"][0] if co_scene.get("dialogue") else None
            shots.append(
                StoryboardShot(
                    shot_id=f"shot_{order + 1:04d}",
                    scene_id=co_scene["scene_id"],
                    order_index=order,
                    shot_type="extreme_close_up" if not co_scene.get("is_action") else "action",
                    camera_angle="low_dramatic",
                    camera_movement=_camera_for(tpl, "suspense", bool(co_scene.get("is_action"))),
                    location=co_scene["location"],
                    characters=co_scene.get("characters", []),
                    character_ids=cids,
                    pose="dramatic mid-moment",
                    emotional_tone=co_scene.get("emotional_tone", "suspense"),
                    visual_description=f"COLD OPEN TEASER: {co_scene['raw_text'][:220]}",
                    dialogue_speaker=first_dlg["speaker"] if first_dlg else None,
                    dialogue_text=first_dlg["text"] if first_dlg else None,
                    duration_sec=_estimate_dialogue_duration(first_dlg["text"]) if first_dlg else 3.2,
                    style_id=st_id,
                    transition=tpl.get("transition_preferences", {}).get("cold_open", "flash_rewind"),
                    is_cold_open=True,
                    reference_assets=refs,
                )
            )
            order += 1

    # 2. COMPLETE CHRONOLOGICAL STORY (every scene & every dialogue line preserved — NO duration cap!)
    for s_idx, sc in enumerate(scenes):
        st_id = _pick_style(s_idx)
        tpl = load_template(st_id)
        tr_pref = tpl.get("transition_preferences", {})
        cids, refs = _refs_for(sc.get("characters", []), st_id)

        # Establishing shot for each scene
        shots.append(
            StoryboardShot(
                shot_id=f"shot_{order + 1:04d}",
                scene_id=sc["scene_id"],
                order_index=order,
                shot_type="establishing" if s_idx == 0 or not sc.get("is_action") else "wide",
                camera_angle="wide_cinematic",
                camera_movement=_camera_for(tpl, "establishing", False),
                location=sc["location"],
                characters=sc.get("characters", []),
                character_ids=cids,
                pose="scene arrival / staging",
                emotional_tone=sc.get("emotional_tone", "neutral"),
                visual_description=f"{sc['title']} ({sc['time_of_day']}): {sc['raw_text'][:180]}",
                duration_sec=2.6 if not sc.get("is_action") else 2.2,
                style_id=st_id,
                transition=tr_pref.get("action" if sc.get("is_action") else "default", "crossfade"),
                reference_assets=refs,
            )
        )
        order += 1

        # One dedicated shot per dialogue line for tight voiceover & character framing
        dlg_list = sc.get("dialogue", [])
        if dlg_list:
            for d_i, dl in enumerate(dlg_list):
                sp_cids, sp_refs = _refs_for([dl["speaker"]], st_id)
                shot_type = "close_up" if d_i % 2 == 0 else "medium"
                if dl.get("emotion") == "action":
                    shot_type = "action"
                elif dl.get("emotion") == "emotional":
                    shot_type = "emotional_insert"
                shots.append(
                    StoryboardShot(
                        shot_id=f"shot_{order + 1:04d}",
                        scene_id=sc["scene_id"],
                        order_index=order,
                        shot_type=shot_type,
                        camera_angle="eye_level" if shot_type != "action" else "dutch_angle",
                        camera_movement=_camera_for(tpl, dl.get("emotion", "neutral"), dl.get("emotion") == "action"),
                        location=sc["location"],
                        characters=[dl["speaker"]],
                        character_ids=sp_cids,
                        pose=f"speaking ({dl.get('emotion', 'neutral')})",
                        emotional_tone=dl.get("emotion", sc.get("emotional_tone", "neutral")),
                        visual_description=f"{dl['speaker']} in {sc['location']}: {dl['text'][:180]}",
                        dialogue_speaker=dl["speaker"],
                        dialogue_text=dl["text"],
                        duration_sec=_estimate_dialogue_duration(dl["text"]),
                        style_id=st_id,
                        transition=tr_pref.get("action" if dl.get("emotion") == "action" else "default", "crossfade"),
                        reference_assets=sp_refs,
                    )
                )
                order += 1
        else:
            # Pure visual / action beat without dialogue
            shots.append(
                StoryboardShot(
                    shot_id=f"shot_{order + 1:04d}",
                    scene_id=sc["scene_id"],
                    order_index=order,
                    shot_type="action" if sc.get("is_action") else "reaction",
                    camera_angle="dynamic_low" if sc.get("is_action") else "eye_level",
                    camera_movement=_camera_for(tpl, sc.get("emotional_tone", "neutral"), bool(sc.get("is_action"))),
                    location=sc["location"],
                    characters=sc.get("characters", []),
                    character_ids=cids,
                    pose="dynamic motion" if sc.get("is_action") else "contemplative hold",
                    emotional_tone=sc.get("emotional_tone", "neutral"),
                    visual_description=sc["raw_text"][:220],
                    duration_sec=3.0 if not sc.get("is_action") else 2.5,
                    style_id=st_id,
                    transition=tr_pref.get("action" if sc.get("is_action") else "default", "crossfade"),
                    reference_assets=refs,
                )
            )
            order += 1

    return shots
