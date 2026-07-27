from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from bullet_chess_arena.catalog import ModelPreset


def download_models(
    presets: Iterable[ModelPreset],
    *,
    models_dir: str | Path,
    lock_path: str | Path,
) -> dict[str, Any]:
    """Download explicit models and pin exact revisions plus file hashes."""

    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise ImportError(
            "model downloads require `pip install 'bullet-chess-arena[models]'`"
        ) from exc

    root = Path(models_dir)
    root.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    locked: list[dict[str, Any]] = []

    for preset in presets:
        info = api.model_info(preset.repository)
        if not info.sha:
            raise RuntimeError(f"could not resolve revision for {preset.repository}")
        destination = root / preset.name
        snapshot_download(
            repo_id=preset.repository,
            revision=info.sha,
            local_dir=destination,
        )
        locked.append(
            {
                **preset.as_dict(),
                "revision": info.sha,
                "files": _hash_tree(destination),
            }
        )

    Path(lock_path).parent.mkdir(parents=True, exist_ok=True)
    lock = {"schema_version": 1, "models": locked}
    Path(lock_path).write_text(
        json.dumps(lock, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return lock


def verify_model_lock(lock_path: str | Path, models_dir: str | Path) -> list[str]:
    lock = json.loads(Path(lock_path).read_text(encoding="utf-8"))
    root = Path(models_dir)
    issues: list[str] = []
    for model in lock.get("models", []):
        model_root = root / model["name"]
        expected = {item["path"]: item for item in model.get("files", [])}
        actual = {item["path"]: item for item in _hash_tree(model_root)}
        for path, item in expected.items():
            if path not in actual:
                issues.append(f"{model['name']}: missing {path}")
            elif actual[path]["sha256"] != item["sha256"]:
                issues.append(f"{model['name']}: checksum mismatch {path}")
        for path in actual.keys() - expected.keys():
            issues.append(f"{model['name']}: unexpected file {path}")
    return issues


def _hash_tree(root: Path) -> list[dict[str, Any]]:
    if not root.is_dir():
        return []
    files: list[dict[str, Any]] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size": path.stat().st_size,
                "sha256": digest.hexdigest(),
            }
        )
    return files
