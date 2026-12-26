"""Phase 10: Seed reproducibility test suite.

Verifies deterministic, reproducible execution across:
1. Python stdlib and NumPy random number generation.
2. PyTorch tensor generation and RNG state.
3. Neural network layer initialization.
4. Forward pass and loss calculation determinism.
5. Identity-disjoint dataset splitting determinism.
"""

from __future__ import annotations

import random
import unittest

import numpy as np
import torch
import torch.nn as nn

import config
from tests.fixtures.dummy import create_dummy_dataset
from datasets.ingest import load_manifest
from datasets.splits import split_by_identity
from models.xception_model import create_model
from utils.seed import set_seed


class Phase10ReproducibilityTests(unittest.TestCase):
    def test_seed_determines_random_and_numpy(self) -> None:
        """Verify set_seed ensures exact reproducibility for random and numpy."""
        set_seed(1234)
        r1 = [random.random() for _ in range(50)]
        np1 = np.random.randn(50)

        set_seed(1234)
        r2 = [random.random() for _ in range(50)]
        np2 = np.random.randn(50)

        self.assertEqual(r1, r2)
        np.testing.assert_array_equal(np1, np2)

    def test_seed_determines_pytorch_tensors(self) -> None:
        """Verify set_seed ensures exact PyTorch tensor generation."""
        set_seed(42, deterministic=True)
        t1 = torch.randn(10, 10, dtype=torch.float32)

        set_seed(42, deterministic=True)
        t2 = torch.randn(10, 10, dtype=torch.float32)

        self.assertTrue(torch.equal(t1, t2), "Tensors generated with same seed must be bitwise identical")

    def test_model_initialization_reproducibility(self) -> None:
        """Verify model weights initialize identically when seeded."""
        set_seed(777, deterministic=True)
        m1 = create_model(pretrained=False, num_classes=1)

        set_seed(777, deterministic=True)
        m2 = create_model(pretrained=False, num_classes=1)

        m1_params = dict(m1.named_parameters())
        m2_params = dict(m2.named_parameters())

        self.assertEqual(m1_params.keys(), m2_params.keys())
        for name in m1_params:
            self.assertTrue(
                torch.equal(m1_params[name], m2_params[name]),
                f"Parameter {name} differed between identical seeded initializations",
            )

    def test_forward_pass_and_loss_reproducibility(self) -> None:
        """Verify forward pass output and loss are deterministic under same seed."""
        set_seed(999, deterministic=True)
        model1 = nn.Sequential(nn.Linear(20, 10), nn.ReLU(), nn.Linear(10, 1))
        x1 = torch.randn(4, 20)
        y1 = torch.tensor([[1.0], [0.0], [1.0], [0.0]])
        out1 = model1(x1)
        loss1 = nn.BCEWithLogitsLoss()(out1, y1)

        set_seed(999, deterministic=True)
        model2 = nn.Sequential(nn.Linear(20, 10), nn.ReLU(), nn.Linear(10, 1))
        x2 = torch.randn(4, 20)
        y2 = torch.tensor([[1.0], [0.0], [1.0], [0.0]])
        out2 = model2(x2)
        loss2 = nn.BCEWithLogitsLoss()(out2, y2)

        self.assertTrue(torch.equal(out1, out2))
        self.assertEqual(float(loss1.item()), float(loss2.item()))

    def test_dataset_split_determinism(self) -> None:
        """Verify dataset splitting produces identical splits with identical seeds."""
        from tempfile import TemporaryDirectory
        from pathlib import Path

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root, manifest = create_dummy_dataset(tmp_path, num_identities=8, seed=42)
            records = load_manifest(manifest, data_root=root)

            splits1 = split_by_identity(records, seed=101)
            splits2 = split_by_identity(records, seed=101)

            for split_name in ("train", "val", "test"):
                paths1 = [r.path for r in splits1[split_name]]
                paths2 = [r.path for r in splits2[split_name]]
                self.assertEqual(
                    paths1,
                    paths2,
                    f"Split {split_name} differed across runs with seed=101",
                )


if __name__ == "__main__":
    unittest.main()
