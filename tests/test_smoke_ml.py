"""Phase 1 ML environment and configuration smoke tests."""

from __future__ import annotations

import unittest


class SmokeMLTests(unittest.TestCase):
    def test_core_ml_and_api_imports(self) -> None:
        import cv2
        import fastapi
        import timm
        import torch
        import torchvision

        self.assertTrue(hasattr(torch, "__version__"))
        self.assertTrue(hasattr(torchvision, "__version__"))
        self.assertTrue(hasattr(timm, "__version__"))
        self.assertTrue(hasattr(cv2, "__version__"))
        self.assertTrue(hasattr(fastapi, "__version__"))

    def test_cpu_tensor_operation(self) -> None:
        import torch

        tensor = torch.ones((2, 3, 16, 16), dtype=torch.float32, device="cpu")
        doubled = tensor * 2.0
        self.assertEqual(tuple(doubled.shape), (2, 3, 16, 16))
        self.assertAlmostEqual(float(doubled.mean().item()), 2.0, places=5)

    def test_config_and_seed_load(self) -> None:
        import config
        from utils.seed import set_seed

        self.assertEqual(config.IMAGE_SIZE, 299)
        self.assertEqual(config.NUM_FRAMES, 16)
        self.assertEqual(config.SEED, 42)
        self.assertIn(config.DEVICE, {"cpu", "cuda"})
        self.assertEqual(config.WEIGHTS_DIR.name, "weights")
        self.assertEqual(config.FACES_DIR.name, "faces")
        self.assertEqual(config.SPLITS_DIR.name, "splits")
        self.assertEqual(config.RESULTS_DIR.name, "results")
        self.assertEqual(config.LOGS_DIR.name, "logs")

        self.assertEqual(set_seed(123), 123)


if __name__ == "__main__":
    unittest.main()
