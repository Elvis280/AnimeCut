"""CLI entry point: python -m pipeline [init|scan|analyze|generate|embed|search|status]."""

import argparse
import json

from . import analyzer, cross_episode, db, ingest, planner
from .config import ensure_directories


def main() -> None:
    parser = argparse.ArgumentParser(description="AMV Generation Engine Pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="Create folders and initialize SQLite library DB")

    p_scan = sub.add_parser("scan", help="Scan input/<anime>/ and register new episodes")
    p_scan.add_argument("--no-legacy", action="store_true", help="Ignore legacy 'raw videos/' folder")

    p_ana = sub.add_parser("analyze", help="Analyze registered episodes and cache scenes/keyframes")
    p_ana.add_argument("--episode-id", type=int, help="Specific episode ID (default: all unanalyzed)")
    p_ana.add_argument("--threshold", type=float, default=0.30, help="FFmpeg scene cut threshold")
    p_ana.add_argument("--whisper", action="store_true", help="Transcribe full episode dialogue into scenes.transcript")
    p_ana.add_argument("--vision", action="store_true", help="Describe keyframes with local Ollama vision model (e.g. qwen2.5vl:3b)")
    p_ana.add_argument("--force", action="store_true", help="Re-analyze even if cached")

    p_gen = sub.add_parser("generate", help="Phase 2: Generate episode-level reel plans (and optionally render)")
    p_gen.add_argument("--episode-id", type=int, required=True, help="Episode ID")
    p_gen.add_argument("--categories", nargs="+", default=["dialogue_hook", "action_drop"], choices=list(planner.CATEGORIES))
    p_gen.add_argument("--ollama", action="store_true", help="Use local Ollama to refine plan")
    p_gen.add_argument("--model", default="qwen2.5:7b", help="Ollama model name")
    p_gen.add_argument("--render", action="store_true", help="Render MP4s using NVENC")

    p_emb = sub.add_parser("embed", help="Phase 3: Embed cached scenes with Ollama nomic-embed-text")
    p_emb.add_argument("--episode-id", type=int, help="Specific episode ID (default: all)")

    p_src = sub.add_parser("search", help="Phase 3: Cross-episode semantic scene search")
    p_src.add_argument("query", help="Natural-language scene query")
    p_src.add_argument("--anime", help="Optional anime folder filter")
    p_src.add_argument("--top-k", type=int, default=8)

    p_xr = sub.add_parser("cross-render", help="Build and render a multi-source cross-episode compilation")
    p_xr.add_argument("query", help="Natural-language scene query")
    p_xr.add_argument("--anime", help="Optional anime folder filter")
    p_xr.add_argument("--clips", type=int, default=10, help="Number of clips in compilation")
    p_xr.add_argument("--beat-sec", type=float, default=0.55, help="Beat interval in seconds")
    p_xr.add_argument("--render", action="store_true", help="Actually render MP4 (default: print manifest)")

    sub.add_parser("recover", help="Reset episodes stuck in 'analyzing' or 'error' back to 'registered'")
    sub.add_parser("readiness", help="Show cross-episode collection completeness report")
    sub.add_parser("status", help="Show library stats and registered episodes")

    args = parser.parse_args()
    ensure_directories()
    db.init_db()

    if args.cmd == "init":
        print("Initialized folders and SQLite DB at library/engine.db")
    elif args.cmd == "scan":
        print(json.dumps(ingest.scan_and_register(include_legacy=not args.no_legacy), indent=2))
    elif args.cmd == "analyze":
        if args.episode_id:
            print(json.dumps(analyzer.analyze_episode(
                args.episode_id, args.threshold, args.force,
                with_whisper=args.whisper, with_vision=args.vision,
            ), indent=2))
        else:
            targets = [e for e in db.list_episodes() if args.force or e["status"] == "registered"]
            print(json.dumps([analyzer.analyze_episode(
                e["id"], args.threshold, args.force,
                with_whisper=args.whisper, with_vision=args.vision,
            ) for e in targets], indent=2))
    elif args.cmd == "generate":
        res = planner.generate_episode_reels(
            episode_id=args.episode_id,
            categories=args.categories,
            use_ollama=args.ollama,
            model=args.model,
            render=args.render,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "embed":
        print(json.dumps(cross_episode.embed_episode_scenes(args.episode_id), indent=2))
    elif args.cmd == "search":
        hits = cross_episode.search_scenes(args.query, anime_name=args.anime, top_k=args.top_k)
        for h in hits:
            print(f"[{h['similarity']:.3f}] ep#{h['episode_id']} ({h['start_sec']:.1f}s-{h['end_sec']:.1f}s) {h['tag']} | {h['description']}")
    elif args.cmd == "cross-render":
        manifest = cross_episode.build_cross_episode_manifest(
            args.query, anime_name=args.anime, n_clips=args.clips, beat_sec=args.beat_sec
        )
        if args.render:
            print(json.dumps(cross_episode.render_cross_episode(manifest), indent=2))
        else:
            print(json.dumps(manifest, indent=2))
    elif args.cmd == "recover":
        print(json.dumps({"reset_to_registered": db.reset_stale_jobs(include_errors=True)}, indent=2))
    elif args.cmd == "readiness":
        print(json.dumps(cross_episode.collection_readiness(), indent=2))
    elif args.cmd == "status":
        print("STATS:", json.dumps(db.summary_stats(), indent=2))
        for ep in db.list_episodes():
            print(f"  #{ep['id']} [{ep['status']}] {ep['anime_name']} | {ep['episode_title']} ({ep['duration_sec']:.1f}s)")


if __name__ == "__main__":
    main()
