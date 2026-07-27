from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from bullet_chess_arena.catalog import load_catalog
from bullet_chess_arena.config import load_config
from bullet_chess_arena.downloads import download_models, verify_model_lock
from bullet_chess_arena.ratings import rebuild_leaderboards
from bullet_chess_arena.storage import JsonlGameStore
from bullet_chess_arena.tournament import run_tournament


def _print_leaderboards(leaderboards: dict[str, list[dict[str, Any]]]) -> None:
    if not leaderboards:
        print("No completed games.")
        return
    for time_control, players in leaderboards.items():
        print(f"\nTime control: {time_control}")
        print(f"{'Rank':>4}  {'Agent':<32} {'Elo':>9} {'W/D/L':>11} {'Games':>7}")
        for rank, player in enumerate(players, start=1):
            wdl = f"{player['wins']}/{player['draws']}/{player['losses']}"
            print(
                f"{rank:>4}  {player['name']:<32} {player['elo']:>9.2f} "
                f"{wdl:>11} {player['games']:>7}"
            )


def _game_update(record: dict[str, Any]) -> None:
    outcome = record.get("outcome") or {}
    print(
        f"[{record['sequence']}] {record['white']['name']} vs "
        f"{record['black']['name']}: {outcome.get('result', 'FAILED')} "
        f"({outcome.get('termination', record.get('runner_error'))})"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bullet-chess-arena")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate-config")
    validate_parser.add_argument("--config", required=True)

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--config", required=True)

    leaderboard_parser = subparsers.add_parser("leaderboard")
    leaderboard_parser.add_argument("--games", required=True)
    leaderboard_parser.add_argument("--json", action="store_true")

    catalog_parser = subparsers.add_parser("catalog")
    catalog_parser.add_argument("--catalog", default="models/catalog.toml")
    catalog_parser.add_argument("--json", action="store_true")

    download_parser = subparsers.add_parser("download-models")
    download_parser.add_argument("--catalog", default="models/catalog.toml")
    download_parser.add_argument("--model", action="append", required=True)
    download_parser.add_argument("--models-dir", default="models/downloaded")
    download_parser.add_argument("--lock", default="models/models.lock.json")

    verify_parser = subparsers.add_parser("verify-models")
    verify_parser.add_argument("--models-dir", default="models/downloaded")
    verify_parser.add_argument("--lock", default="models/models.lock.json")

    args = parser.parse_args(argv)

    if args.command == "validate-config":
        config = load_config(args.config)
        print(
            f"Configuration is valid: {len(config.agents)} agents, "
            f"time control {config.time_control.key}"
        )
        return 0

    if args.command == "run":
        config = load_config(args.config)
        run_tournament(config, on_game=_game_update)
        records = JsonlGameStore(config.run.games_path).records()
        _print_leaderboards(rebuild_leaderboards(records))
        return 0

    if args.command == "catalog":
        presets = load_catalog(args.catalog)
        if args.json:
            print(json.dumps([preset.as_dict() for preset in presets], indent=2))
        else:
            for preset in presets:
                print(
                    f"{preset.name:<34} {preset.parameters_billions:>5g}B  "
                    f"{preset.recommended_gpus} GPU  {preset.modality:<6}  "
                    f"{preset.repository}"
                )
        return 0

    if args.command == "download-models":
        presets = load_catalog(args.catalog)
        selected_names = set(args.model)
        selected = tuple(preset for preset in presets if preset.name in selected_names)
        missing = selected_names - {preset.name for preset in selected}
        if missing:
            parser.error(f"unknown model preset(s): {', '.join(sorted(missing))}")
        download_models(selected, models_dir=args.models_dir, lock_path=args.lock)
        print(f"Downloaded and locked {len(selected)} model(s).")
        return 0

    if args.command == "verify-models":
        issues = verify_model_lock(args.lock, args.models_dir)
        if issues:
            for issue in issues:
                print(issue)
            return 2
        print("All locked model files match.")
        return 0

    records = JsonlGameStore(Path(args.games)).records()
    leaderboards = rebuild_leaderboards(records)
    if args.json:
        print(json.dumps(leaderboards, indent=2, sort_keys=True))
    else:
        _print_leaderboards(leaderboards)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
