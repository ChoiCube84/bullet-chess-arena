from __future__ import annotations

import unittest
from pathlib import Path

from bullet_chess_arena.config import load_config
from bullet_chess_arena.resources import GpuAllocation, ResourcePolicy


class ConfigTests(unittest.TestCase):
    def test_example_validates_without_contacting_models(self):
        config = load_config(Path("configs/example.toml"))
        self.assertEqual(len(config.agents), 2)
        self.assertEqual(config.time_control.key, "60+0")

    def test_managed_vllm_config_selects_only_current_pair(self):
        config = load_config(Path("configs/managed-vllm.toml"))

        specs = config.server_specs({"qwen3-8b-react"})

        self.assertTrue(config.run.manage_servers)
        self.assertEqual(len(specs), 1)
        self.assertEqual(specs[0].gpu_devices, (1,))
        self.assertEqual(specs[0].command[:2], ("vllm", "serve"))
        self.assertEqual(specs[0].health_url, "http://127.0.0.1:8002/v1/models")


    def test_resource_policy_rejects_overlap(self):
        policy = ResourcePolicy()
        with self.assertRaises(ValueError):
            policy.validate_pair(GpuAllocation((0,)), GpuAllocation((0, 1)))

    def test_model_cannot_request_three_gpus(self):
        with self.assertRaises(ValueError):
            GpuAllocation((0, 1, 2))


if __name__ == "__main__":
    unittest.main()
