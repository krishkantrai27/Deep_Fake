"""Phase 7 tests: Grad-CAM explainability, bounded heatmaps, Jet overlays, and temporal attention.

Tests:
1. Heatmap shape == input spatial dimensions (both 2D and sequence).
2. Heatmap range strictly in [0, 1].
3. Heatmap is non-constant (max > min, std > 0).
4. Saliency sanity check: map changes significantly when model weights are randomized.
5. Grad-CAM++ variant produces valid normalized heatmaps.
6. Jet colormap overlay produces uint8 RGB (H, W, 3) blended image.
7. Temporal attention ranking properly orders frames by learned attention weight.
8. Demo overlays generation script integration.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from explainability import (
    GradCAM,
    GradCAMPlusPlus,
    TemporalGradCAM,
    apply_colormap_on_image,
    bilinear_upsample_heatmap,
    find_last_conv_layer,
    heatmap_to_jet_image,
    normalize_heatmap,
    rank_temporal_frames,
    render_attention_bar_chart,
)
from explainability.generate_demo_overlays import generate_demo_gradcam_overlays
from models.hybrid import HybridModel, create_hybrid_model
from models.xception_model import FourChannelSpatialCNN, create_4channel_model


# ---------------------------------------------------------------------------
# Test Fixtures / Helpers
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def hybrid_model():
    """Create a lightweight HybridModel instance for testing."""
    model = create_hybrid_model(pretrained=False)
    model.eval()
    return model


@pytest.fixture(scope="module")
def spatial_model():
    """Create a 4-channel spatial model for testing."""
    model = FourChannelSpatialCNN(pretrained=False)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Core Contract Tests required by Phase 7 Prompt:
# shape == input, range [0,1], non-constant, map changes when weights randomized
# ---------------------------------------------------------------------------
class TestGradCAMCoreContract:
    def test_heatmap_shape_matches_input_spatial_dimensions(self, spatial_model):
        """Grad-CAM heatmap spatial dimensions must exactly match input (H, W)."""
        H, W = 128, 128
        x = torch.randn(1, 4, H, W)
        cam_engine = GradCAM(model=spatial_model)
        result = cam_engine.generate(x)

        assert result.heatmaps.shape == (H, W), (
            f"Expected heatmap shape ({H}, {W}), got {result.heatmaps.shape}"
        )

    def test_sequence_heatmap_shape_matches_input(self, hybrid_model):
        """For sequence input (1, T, 4, H, W), heatmaps shape must be (T, H, W)."""
        T, H, W = 4, 128, 128
        seq = torch.randn(1, T, 4, H, W)
        cam_engine = GradCAM(model=hybrid_model)
        result = cam_engine.generate(seq)

        assert result.heatmaps.shape == (T, H, W), (
            f"Expected sequence heatmap shape ({T}, {H}, {W}), got {result.heatmaps.shape}"
        )

    def test_heatmap_range_strictly_zero_to_one(self, spatial_model, hybrid_model):
        """Every value in the generated heatmap must strictly lie in [0.0, 1.0]."""
        # Test 2D spatial model
        x = torch.randn(1, 4, 128, 128)
        cam_engine = GradCAM(model=spatial_model)
        result_2d = cam_engine.generate(x)
        assert float(result_2d.heatmaps.min()) >= 0.0, f"Min < 0: {result_2d.heatmaps.min()}"
        assert float(result_2d.heatmaps.max()) <= 1.0, f"Max > 1: {result_2d.heatmaps.max()}"

        # Test sequence model
        seq = torch.randn(1, 3, 4, 128, 128)
        cam_seq = GradCAM(model=hybrid_model)
        result_seq = cam_seq.generate(seq)
        assert float(result_seq.heatmaps.min()) >= 0.0
        assert float(result_seq.heatmaps.max()) <= 1.0

    def test_heatmap_is_non_constant(self, spatial_model):
        """Heatmap must be informative and non-constant (max > min, positive variance)."""
        torch.manual_seed(42)
        x = torch.randn(1, 4, 128, 128)
        cam_engine = GradCAM(model=spatial_model)
        result = cam_engine.generate(x)

        heatmap = result.heatmaps
        val_range = float(heatmap.max() - heatmap.min())
        val_std = float(np.std(heatmap))

        assert val_range > 0.01, f"Expected non-trivial range, got {val_range}"
        assert val_std > 1e-4, f"Expected non-trivial standard deviation, got {val_std}"

    def test_map_changes_when_weights_randomized(self):
        """Saliency sanity check: map changes when model weights are randomized.
        
        Per Adebayo et al. (NeurIPS 2018), explainability maps that depend on learned
        parameters must change when weights are randomized.
        """
        torch.manual_seed(101)
        model = FourChannelSpatialCNN(pretrained=False)
        model.eval()

        x = torch.randn(1, 4, 128, 128)

        # 1. Compute map on original model
        cam_engine = GradCAM(model=model)
        res_before = cam_engine.generate(x)
        map_before = res_before.heatmaps.copy()

        # 2. Randomize weights of the last conv layer and classifier head
        _, last_conv = find_last_conv_layer(model)
        with torch.no_grad():
            nn.init.normal_(last_conv.weight, mean=0.0, std=1.0)
            if last_conv.bias is not None:
                nn.init.normal_(last_conv.bias, mean=0.0, std=1.0)

        # 3. Compute map on randomized model
        res_after = cam_engine.generate(x)
        map_after = res_after.heatmaps.copy()

        # 4. Assert maps are distinct
        abs_diff = np.abs(map_before - map_after)
        mean_diff = float(np.mean(abs_diff))
        max_diff = float(np.max(abs_diff))

        assert not np.allclose(map_before, map_after, atol=1e-3), "Maps should not be identical"
        assert mean_diff > 0.01, f"Expected noticeable shift after randomization, got mean diff {mean_diff}"
        assert max_diff > 0.05, f"Expected max diff > 0.05, got {max_diff}"

    def test_proposed_hybrid_final_conv_layer_and_saliency_sanity_check(self):
        torch.manual_seed(202)
        model = create_hybrid_model(pretrained=False)
        model.eval()
        layer_name, last_conv = find_last_conv_layer(model)
        self.assert_layer_name = layer_name
        assert layer_name == "backbone.conv4.pointwise"

        seq = torch.randn(1, 2, 4, 128, 128)
        cam_engine = GradCAM(model=model)
        assert cam_engine.layer_name == "backbone.conv4.pointwise"

        res_before = cam_engine.generate(seq)
        map_before = res_before.heatmaps.copy()

        with torch.no_grad():
            nn.init.normal_(last_conv.weight, mean=0.0, std=1.0)
            if last_conv.bias is not None:
                nn.init.normal_(last_conv.bias, mean=0.0, std=1.0)
            nn.init.normal_(model.classifier.weight, mean=0.0, std=1.0)

        res_after = cam_engine.generate(seq)
        map_after = res_after.heatmaps.copy()
        mean_diff = float(np.mean(np.abs(map_before - map_after)))
        assert mean_diff > 0.01, f"Hybrid saliency sanity check failed: mean_diff={mean_diff}"


# ---------------------------------------------------------------------------
# Grad-CAM++ and Colormap Overlay Tests
# ---------------------------------------------------------------------------
class TestGradCAMVariantsAndOverlay:
    def test_gradcam_plus_plus_variant(self, spatial_model):
        """Grad-CAM++ generates valid bounded heatmap."""
        x = torch.randn(1, 4, 128, 128)
        cam_pp = GradCAMPlusPlus(model=spatial_model)
        result = cam_pp.generate(x)

        assert result.method == "Grad-CAM++"
        assert result.heatmaps.shape == (128, 128)
        assert result.heatmaps.min() >= 0.0
        assert result.heatmaps.max() <= 1.0

    def test_bilinear_upsampling_exact_dimensions(self):
        """bilinear_upsample_heatmap resizes coarse feature maps to target resolution."""
        coarse = np.random.rand(10, 10).astype(np.float32)
        upsampled = bilinear_upsample_heatmap(coarse, target_size=(299, 299))
        assert upsampled.shape == (299, 299)
        assert upsampled.dtype == np.float32

    def test_apply_colormap_on_image_jet(self):
        """apply_colormap_on_image blends RGB image with Jet colormap into (H, W, 3) uint8."""
        img = Image.new("RGB", (200, 200), color=(128, 128, 128))
        heatmap = np.random.rand(200, 200).astype(np.float32)

        overlay = apply_colormap_on_image(img, heatmap, alpha=0.58)
        assert isinstance(overlay, np.ndarray)
        assert overlay.shape == (200, 200, 3)
        assert overlay.dtype == np.uint8
        assert 0 <= overlay.min() <= 255
        assert 0 <= overlay.max() <= 255

    def test_heatmap_to_jet_image(self):
        """heatmap_to_jet_image converts 2D normalized float to 3-channel RGB image."""
        heatmap = np.linspace(0.0, 1.0, 100).reshape(10, 10)
        jet_img = heatmap_to_jet_image(heatmap)
        assert jet_img.shape == (10, 10, 3)
        assert jet_img.dtype == np.uint8


# ---------------------------------------------------------------------------
# Temporal Attention Tests
# ---------------------------------------------------------------------------
class TestTemporalAttentionRanking:
    def test_temporal_attention_ranking_order(self, hybrid_model):
        """top_frames in GradCAMResult are ordered descending by attention weight."""
        T, H, W = 4, 128, 128
        seq = torch.randn(1, T, 4, H, W)
        imgs = [Image.new("RGB", (H, W), color=(i * 40, i * 40, i * 40)) for i in range(T)]

        temporal_cam = TemporalGradCAM(model=hybrid_model)
        result = temporal_cam.generate(seq, source_images=imgs)

        assert result.attention_weights is not None
        assert len(result.attention_weights) == T
        # Attention weights should sum to 1.0
        assert np.isclose(np.sum(result.attention_weights), 1.0, atol=1e-4)

        assert len(result.top_frames) == T
        # Check ranks and descending order
        weights_in_ranked_order = [f.attention_weight for f in result.top_frames]
        for i in range(len(weights_in_ranked_order) - 1):
            assert weights_in_ranked_order[i] >= weights_in_ranked_order[i + 1]

        # Check ranks match 1..T
        ranks = [f.rank for f in result.top_frames]
        assert ranks == list(range(1, T + 1))

    def test_render_attention_bar_chart(self):
        """render_attention_bar_chart returns valid RGB chart image."""
        weights = np.array([0.1, 0.4, 0.3, 0.2], dtype=np.float32)
        chart = render_attention_bar_chart(weights, width=400, height=180)
        assert chart.shape == (180, 400, 3)
        assert chart.dtype == np.uint8


# ---------------------------------------------------------------------------
# Demo Generator Acceptance Test
# ---------------------------------------------------------------------------
class TestDemoOverlaysGeneration:
    def test_demo_gradcam_acceptance_outputs(self, tmp_path, monkeypatch):
        repo_root = Path(__file__).resolve().parents[1]
        monkeypatch.chdir(repo_root)
        demo_dir = tmp_path / "gradcam_test"
        manifest = generate_demo_gradcam_overlays(
            output_dir=str(demo_dir),
            test_csv="tests/fixtures/splits/test.csv",
            weights_path="weights/hybrid.pth",
            device="cpu",
        )

        assert manifest["total_samples"] == 10
        assert manifest["real_count"] == 5
        assert manifest["fake_count"] == 5

        # Verify all 10 expected files exist
        for i in range(1, 6):
            real_file = demo_dir / f"real_{i:02d}.png"
            fake_file = demo_dir / f"fake_{i:02d}.png"
            assert real_file.exists(), f"Missing {real_file}"
            assert fake_file.exists(), f"Missing {fake_file}"

            # Check that files are non-empty valid images
            im_real = Image.open(real_file)
            assert im_real.size == (299, 299)
            im_fake = Image.open(fake_file)
            assert im_fake.size == (299, 299)
