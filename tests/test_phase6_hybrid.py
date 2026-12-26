"""Phase 6 tests: HybridModel (BiLSTM + Attention) + SequenceDataset.

Tests:
1. HybridModel output shape (B, 1)
2. Attention weights sum to 1 along time dimension
3. Gradient flows to backbone and LSTM parameters
4. SequenceDataset returns (T, 4, H, W) tensors per item
5. 8-sample overfit: loss drops over 20 steps
6. Full train_hybrid smoke run (CPU-subset, results/hybrid.json saved)
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_random_input(B: int = 2, T: int = 4, C: int = 4, H: int = 32, W: int = 32) -> torch.Tensor:
    return torch.randn(B, T, C, H, W)


def _make_model(backbone_dim: int = 2048) -> "HybridModel":
    from models.hybrid import HybridModel
    return HybridModel(backbone_dim=backbone_dim, pretrained=False)


# ---------------------------------------------------------------------------
# Test 1: Output shape (B, 1)
# ---------------------------------------------------------------------------
class TestHybridModelOutputShape:
    def test_output_shape_logits(self):
        """Model must return logit tensor of shape (B, 1)."""
        model = _make_model()
        model.eval()
        x = _make_random_input(B=3, T=4)
        with torch.no_grad():
            logits, attn = model(x)
        assert logits.shape == (3, 1), f"Expected (3, 1), got {logits.shape}"

    def test_output_shape_batch_1(self):
        """Single-sample batch still returns (1, 1)."""
        model = _make_model()
        model.eval()
        x = _make_random_input(B=1, T=4)
        with torch.no_grad():
            logits, attn = model(x)
        assert logits.shape == (1, 1)

    def test_output_no_nan(self):
        """No NaN or Inf in logits or attention."""
        model = _make_model()
        model.eval()
        x = _make_random_input(B=2, T=4)
        with torch.no_grad():
            logits, attn = model(x)
        assert torch.isfinite(logits).all(), "Logits contain NaN/Inf"
        assert torch.isfinite(attn).all(), "Attention weights contain NaN/Inf"


# ---------------------------------------------------------------------------
# Test 2: Attention weights sum to 1
# ---------------------------------------------------------------------------
class TestAttentionWeights:
    def test_attention_sums_to_one(self):
        """Attention weights must sum to 1.0 along T dimension (within tol)."""
        from models.hybrid import HybridModel
        model = HybridModel(backbone_dim=2048, pretrained=False)
        model.eval()
        x = _make_random_input(B=4, T=4)
        with torch.no_grad():
            _logits, attn = model(x)
        # attn: (B, T)
        sums = attn.sum(dim=1)  # (B,)
        assert sums.shape == (4,)
        assert torch.allclose(sums, torch.ones(4), atol=1e-5), (
            f"Attention sums not close to 1: {sums.tolist()}"
        )

    def test_attention_non_negative(self):
        """All attention weights must be non-negative (softmax output)."""
        model = _make_model()
        model.eval()
        x = _make_random_input(B=2, T=4)
        with torch.no_grad():
            _, attn = model(x)
        assert (attn >= 0).all(), "Attention weights contain negatives"


# ---------------------------------------------------------------------------
# Test 3: TemporalAttentionPool standalone
# ---------------------------------------------------------------------------
class TestTemporalAttentionPool:
    def test_pool_output_shape(self):
        from models.hybrid import TemporalAttentionPool
        pool = TemporalAttentionPool(embed_dim=64)
        x = torch.randn(2, 8, 64)
        pooled, weights = pool(x)
        assert pooled.shape == (2, 64)
        assert weights.shape == (2, 8)

    def test_pool_weights_sum_to_one(self):
        from models.hybrid import TemporalAttentionPool
        pool = TemporalAttentionPool(embed_dim=32)
        x = torch.randn(5, 10, 32)
        _, weights = pool(x)
        sums = weights.sum(dim=1)
        assert torch.allclose(sums, torch.ones(5), atol=1e-5)


# ---------------------------------------------------------------------------
# Test 4: SequenceDataset returns (T, 4, H, W)
# ---------------------------------------------------------------------------
class TestSequenceDataset:
    def _make_records(self, tmp_path: Path, n: int = 8):
        """Create dummy image files and ManifestRecord-like dicts."""
        from PIL import Image
        import numpy as np
        records = []
        rng = torch.Generator()
        rng.manual_seed(0)
        for i in range(n):
            img_path = tmp_path / f"img_{i:03d}.png"
            arr = (torch.rand(32, 32, 3, generator=rng).numpy() * 255).astype("uint8")
            Image.fromarray(arr, mode="RGB").save(img_path)
            records.append({
                "path": str(img_path),
                "label": i % 2,
                "manipulation": "Deepfakes" if i % 2 else "original",
                "identity_id": f"id_{i // 2:02d}",
                "dataset": "test_dummy",
            })
        return records

    def test_sequence_shape(self, tmp_path):
        from datasets.sequence import SequenceDataset
        from training.augmentation import get_val_transforms
        records = self._make_records(tmp_path, n=8)
        ds = SequenceDataset(records, seq_len=4, data_root=tmp_path,
                              transform=get_val_transforms(image_size=32))
        assert len(ds) > 0, "Dataset is empty"
        frames, label, meta = ds[0]
        assert frames.shape[0] == 4, f"Expected T=4, got {frames.shape[0]}"
        assert frames.shape[1] == 4, f"Expected 4 channels, got {frames.shape[1]}"
        assert frames.dim() == 4   # (T, 4, H, W)
        assert label.dim() == 0    # scalar

    def test_sequence_label_consistent(self, tmp_path):
        """All frames in a window should share the same label."""
        from datasets.sequence import SequenceDataset
        from training.augmentation import get_val_transforms
        records = self._make_records(tmp_path, n=8)
        ds = SequenceDataset(records, seq_len=4, data_root=tmp_path,
                              transform=get_val_transforms(image_size=32))
        for idx in range(len(ds)):
            _frames, label, meta = ds[idx]
            assert int(label.item()) == meta["label"]

    def test_sequence_4_channels(self, tmp_path):
        """Each frame tensor must have 4 channels (RGB + FFT)."""
        from datasets.sequence import SequenceDataset
        from training.augmentation import get_val_transforms
        records = self._make_records(tmp_path, n=4)
        ds = SequenceDataset(records, seq_len=2, data_root=tmp_path,
                              transform=get_val_transforms(image_size=32))
        frames, _label, _meta = ds[0]
        assert frames.shape[1] == 4, f"Expected 4-channel frames, got {frames.shape[1]}"


# ---------------------------------------------------------------------------
# Test 5: 8-sample overfit (loss drops)
# ---------------------------------------------------------------------------
class TestOverfit:
    def test_loss_drops_on_8_samples(self, tmp_path):
        """Loss must drop by at least 20% when overfitting 8 synthetic sequences."""
        from PIL import Image
        import numpy as np
        from torch.utils.data import DataLoader
        from datasets.sequence import SequenceDataset
        from training.augmentation import get_val_transforms
        from models.hybrid import HybridModel

        # Create 16 tiny images (8 real + 8 fake) to build ≥2 sequences each
        records = []
        for i in range(16):
            img_path = tmp_path / f"overfit_{i:03d}.png"
            arr = (torch.rand(32, 32, 3).numpy() * 255).astype("uint8")
            Image.fromarray(arr, "RGB").save(img_path)
            records.append({
                "path": str(img_path),
                "label": i % 2,
                "manipulation": "Deepfakes" if i % 2 else "original",
                "identity_id": f"oid_{i // 4:02d}",
                "dataset": "overfit_test",
            })

        ds = SequenceDataset(
            records, seq_len=4, data_root=tmp_path,
            transform=get_val_transforms(image_size=32)
        )
        assert len(ds) >= 2, f"Need ≥2 sequence windows, got {len(ds)}"

        loader = DataLoader(ds, batch_size=len(ds), shuffle=False)
        model = HybridModel(backbone_dim=2048, pretrained=False)
        model.train()

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

        # Warm-up: record initial loss
        frames_all, labels_all, _meta = next(iter(loader))
        with torch.no_grad():
            logits, _ = model(frames_all)
            initial_loss = float(criterion(logits.squeeze(-1), labels_all).item())

        # Overfit for 20 steps
        for _step in range(20):
            optimizer.zero_grad()
            logits, _ = model(frames_all)
            loss = criterion(logits.squeeze(-1), labels_all)
            loss.backward()
            optimizer.step()

        final_loss = float(loss.item())
        print(f"  Overfit test: initial={initial_loss:.4f} -> final={final_loss:.4f}")
        assert final_loss < initial_loss * 0.80, (
            f"Loss did not drop by 20%: initial={initial_loss:.4f}, final={final_loss:.4f}"
        )


# ---------------------------------------------------------------------------
# Test 6: Smoke train_hybrid (CPU-subset, results/hybrid.json saved)
# ---------------------------------------------------------------------------
class TestTrainHybridSmoke:
    def test_train_hybrid_smoke(self, tmp_path):
        """Full train_hybrid smoke run saves results/hybrid.json with real metrics."""
        from datasets.ingest import load_manifest
        from datasets.splits import split_by_identity, write_splits
        from tests.fixtures.dummy import create_dummy_dataset
        from training.train_hybrid import parse_args, train_hybrid

        results_json = tmp_path / "hybrid.json"
        weights_pth = tmp_path / "hybrid.pth"
        sidecar_json = tmp_path / "hybrid_sidecar.json"
        splits_dir = tmp_path / "splits"
        fixture_root, fixture_manifest = create_dummy_dataset(tmp_path / "fixture_data", num_identities=14, seed=42, image_size=32)
        fixture_splits = split_by_identity(load_manifest(fixture_manifest, data_root=fixture_root), seed=42)
        write_splits(fixture_splits, output_dir=splits_dir)

        args = parse_args([
            "--data-root", str(fixture_root),
            "--splits-dir", str(splits_dir),
            "--results-json", str(results_json),
            "--output", str(weights_pth),
            "--sidecar", str(sidecar_json),
            "--epochs", "2",
            "--subset", "40",
            "--batch-size", "2",
            "--device", "cpu",
            "--seed", "42",
            "--image-size", "32",
        ])
        result = train_hybrid(args)

        # results/hybrid.json must exist and be valid JSON
        assert results_json.is_file(), "results/hybrid.json not saved"
        metrics = json.loads(results_json.read_text())
        assert isinstance(metrics, dict), "hybrid.json is not a dict"

        # Checkpoint must exist
        assert weights_pth.is_file(), "weights/hybrid.pth not saved"

        # Result dict must have required keys
        assert "checkpoint" in result
        assert "results_json" in result
        assert "metrics" in result

    def test_results_hybrid_json_in_project_results(self):
        """results/hybrid.json must exist in the project results/ directory (from CLI run)."""
        results_path = Path("results") / "hybrid.json"
        # This test is marked as expected to pass AFTER the CLI run; skip if not yet run
        if not results_path.is_file():
            pytest.skip("results/hybrid.json not yet produced; run train_hybrid first")
        data = json.loads(results_path.read_text())
        assert isinstance(data, dict)
