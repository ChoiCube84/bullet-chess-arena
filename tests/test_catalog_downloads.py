from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bullet_chess_arena.catalog import load_catalog
from bullet_chess_arena.downloads import _hash_tree, verify_model_lock


class ModelCatalogTests(unittest.TestCase):
    def test_catalog_is_current_local_only_and_never_exceeds_two_gpus(self):
        presets = load_catalog("models/catalog.toml")

        self.assertGreaterEqual(len(presets), 8)
        self.assertTrue(all(item.recommended_gpus <= 2 for item in presets))
        self.assertTrue(all("/" in item.repository for item in presets))

    def test_lock_verifier_detects_file_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models_dir = root / "models"
            model_dir = models_dir / "tiny"
            model_dir.mkdir(parents=True)
            weights = model_dir / "weights.bin"
            weights.write_bytes(b"known weights")
            lock_path = root / "models.lock.json"
            lock_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "models": [
                            {"name": "tiny", "files": _hash_tree(model_dir)}
                        ],
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(verify_model_lock(lock_path, models_dir), [])
            weights.write_bytes(b"changed weights")
            self.assertEqual(
                verify_model_lock(lock_path, models_dir),
                ["tiny: checksum mismatch weights.bin"],
            )


if __name__ == "__main__":
    unittest.main()
