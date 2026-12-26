"""CLI-first entry point for AnimeCut v2 (Script -> Motion-Comic Engine)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from animecut.core.config import ensure_workspace_dirs
from animecut.core.media import check_nvenc, get_vram_status
from animecut.orchestration import pipeline as orch
from animecut.templates.registry import list_templates


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="animecut", description="AnimeCut — Local AI Motion-Comic Generation Engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="Initialize workspace directories and inspect local hardware")
    sub.add_parser("templates", help="List available visual art templates")

    p_cr = sub.add_parser("create", help="Create a project from a script file (.txt/.md/.fountain)")
    p_cr.add_argument("project_id")
    p_cr.add_argument("script")
    p_cr.add_argument("--template", default="anime")
    p_cr.add_argument("--mode", choices=["single_style", "multi_style"], default="single_style")
    p_cr.add_argument("--music", default=None)

    p_an = sub.add_parser("analyze", help="Analyze script scenes, characters, and cold open")
    p_an.add_argument("project_id")
    p_an.add_argument("--ollama", action="store_true", help="Optionally enrich scenes with local Ollama")

    p_ch = sub.add_parser("characters", help="Generate Character Bible & style-specific references")
    p_ch.add_argument("project_id")
    p_ch.add_argument("--all-templates", action="store_true")
    p_ch.add_argument("--backend", choices=["procedural", "diffusers"], default="procedural")
    p_ch.add_argument("--auto-approve", action="store_true")

    p_ap = sub.add_parser("approve", help="Approve generated character designs before full story generation")
    p_ap.add_argument("project_id")
    p_ap.add_argument("--character", default=None, help="Specific char_id (default: approve all)")

    p_sb = sub.add_parser("storyboard", help="Generate shot-by-shot storyboard (cold open + full story)")
    p_sb.add_argument("project_id")

    p_gen = sub.add_parser("generate", help="Generate shot illustrations, consistency checks, and local TTS audio")
    p_gen.add_argument("project_id")
    p_gen.add_argument("--backend", choices=["procedural", "diffusers"], default=None)

    p_ren = sub.add_parser("render", help="Animate shots, build EDL, mix audio, and render MP4")
    p_ren.add_argument("project_id")
    p_ren.add_argument("--width", type=int, default=None)
    p_ren.add_argument("--height", type=int, default=None)
    p_ren.add_argument("--fps", type=int, default=None)

    p_res = sub.add_parser("resume", help="Resume project from the first incomplete stage")
    p_res.add_argument("project_id")
    p_res.add_argument("--backend", choices=["procedural", "diffusers"], default=None)
    p_res.add_argument("--ollama", action="store_true")

    p_st = sub.add_parser("status", help="Show project stage status and asset counts")
    p_st.add_argument("project_id")

    p_ex = sub.add_parser("export", help="Copy verified render to output/<project_id>.mp4")
    p_ex.add_argument("project_id")

    args = parser.parse_args(argv)
    ensure_workspace_dirs()

    if args.cmd == "init":
        print(json.dumps({"templates": list_templates(), "nvenc": check_nvenc(), "vram": get_vram_status()}, indent=2))
    elif args.cmd == "templates":
        print("\n".join(list_templates()))
    elif args.cmd == "create":
        print(json.dumps(orch.create_project(args.project_id, args.script, args.template, args.mode, args.music), indent=2))
    elif args.cmd == "analyze":
        print(json.dumps(orch.run_analyze(args.project_id, use_ollama=args.ollama), indent=2))
    elif args.cmd == "characters":
        print(json.dumps(orch.run_characters(
            args.project_id, all_templates=args.all_templates, backend=args.backend, auto_approve=args.auto_approve
        ), indent=2))
    elif args.cmd == "approve":
        print(json.dumps(orch.run_approve_characters(args.project_id, char_id=args.character), indent=2))
    elif args.cmd == "storyboard":
        print(json.dumps(orch.run_storyboard(args.project_id), indent=2))
    elif args.cmd == "generate":
        print(json.dumps(orch.run_generate(args.project_id, backend=args.backend), indent=2))
    elif args.cmd == "render":
        print(json.dumps(orch.run_render(args.project_id, args.width, args.height, args.fps), indent=2))
    elif args.cmd == "resume":
        print(json.dumps(orch.run_resume(args.project_id, backend=args.backend, use_ollama=args.ollama), indent=2))
    elif args.cmd == "status":
        print(json.dumps(orch.get_status(args.project_id), indent=2))
    elif args.cmd == "export":
        print(json.dumps(orch.run_export(args.project_id), indent=2))


if __name__ == "__main__":
    main()
