import argparse
import glob
import json

import chess


def iter_files(patterns: list[str]) -> list[str]:
    files: list[str] = []
    for pat in patterns:
        files.extend(glob.glob(pat))
    files = sorted(set(files))
    return files


def validate_file(path: str) -> list[str]:
    issues: list[str] = []

    try:
        with open(path, "r") as f:
            data = json.load(f)
    except Exception as e:
        return [f"{path}: failed to load JSON: {e}"]

    if not isinstance(data, list):
        return [f"{path}: root is not a list"]

    for i, move in enumerate(data):
        if not isinstance(move, dict):
            issues.append(f"{path}#{i+1}: move entry is not an object")
            continue

        fen = move.get("fen")
        action = move.get("action")
        dur = move.get("duration")
        t = move.get("time_remaining")

        if not isinstance(fen, str) or not fen:
            issues.append(f"{path}#{i+1}: missing/invalid fen")
            continue

        if not isinstance(action, str) or not action:
            issues.append(f"{path}#{i+1}: missing/invalid action")
            continue

        if not isinstance(dur, (int, float)):
            issues.append(f"{path}#{i+1}: missing/invalid duration")

        if not isinstance(t, (int, float)):
            issues.append(f"{path}#{i+1}: missing/invalid time_remaining")

        try:
            board = chess.Board(fen)
        except Exception as e:
            issues.append(f"{path}#{i+1}: bad fen: {e}")
            continue

        try:
            mv = chess.Move.from_uci(action)
        except Exception as e:
            issues.append(f"{path}#{i+1}: bad UCI action '{action}': {e}")
            continue

        if mv not in board.legal_moves:
            issues.append(f"{path}#{i+1}: illegal action '{action}' for fen")
            continue

        board.push(mv)

        fen_after = move.get("fen_after")
        if isinstance(fen_after, str) and fen_after:
            if board.fen() != fen_after:
                issues.append(
                    f"{path}#{i+1}: fen_after mismatch (computed vs recorded)"
                )

    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate match_*.json transcripts")
    parser.add_argument(
        "patterns",
        nargs="*",
        default=["match_*.json"],
        help="Glob patterns (default: match_*.json)",
    )
    args = parser.parse_args()

    files = iter_files(args.patterns)
    if not files:
        print("No files matched.")
        return 1

    total_issues = 0
    for path in files:
        issues = validate_file(path)
        if issues:
            total_issues += len(issues)
            for line in issues:
                print(line)

    if total_issues:
        print(f"\nFound {total_issues} issue(s).")
        return 2

    print("All transcripts look consistent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
