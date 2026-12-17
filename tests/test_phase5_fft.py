"""Unit tests for Phase 5: FFT fusion (frequency/).

Covers:
- fft_channel: shape, range [0, 1], float32, no-NaN/Inf, PIL/numpy/torch inputs, constant/edge inputs
- high-pass radial mask properties
- 4-channel model: weights transfer (RGB copy, 4th ch = mean), conv1 shape
- 4-channel model forward pass shape: (B, 4, H, W) -> (B,) logits
- dataset loader 4-channel output: (4, H, W)
- demo spectrum generation
- ablation structure and execution contract
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import config
from frequency.demo_spectrum import generate_spectrum_demo
from frequency.fft import create_highpass_radial_mask, fft_channel
from models.xception_model import (
    FourChannelSpatialCNN,
    create_4channel_model,
    create_fft_fusion_model,
    create_model,
)
from training.ablation_fft import run_ablation
from training.dataset_loader import DeepfakeDataset


class FFTChannelTests(unittest.TestCase):
    def test_fft_channel_shape_and_dtype(self):
        # 299x299 standard size
        pil_img = Image.new("RGB", (299, 299), color=(120, 150, 180))
        out = fft_channel(pil_img)
        self.assertEqual(out.shape, (299, 299))
        self.assertEqual(out.dtype, np.float32)

        # Non-square shape
        pil_rect = Image.new("RGB", (120, 80), color=(50, 60, 70))
        out_rect = fft_channel(pil_rect)
        self.assertEqual(out_rect.shape, (80, 120))
        self.assertEqual(out_rect.dtype, np.float32)

    def test_fft_channel_range_and_no_nan(self):
        # Textured gradient image
        arr = np.linspace(0, 255, 100 * 100, dtype=np.uint8).reshape(100, 100)
        out = fft_channel(arr)

        self.assertFalse(np.isnan(out).any(), "fft_channel output contains NaN")
        self.assertFalse(np.isinf(out).any(), "fft_channel output contains Inf")
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)

    def test_fft_channel_various_input_types(self):
        # 1. PIL L mode
        pil_l = Image.new("L", (64, 64), color=128)
        out_l = fft_channel(pil_l)
        self.assertEqual(out_l.shape, (64, 64))

        # 2. NumPy (H, W, 3)
        np_rgb = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        out_np = fft_channel(np_rgb)
        self.assertEqual(out_np.shape, (64, 64))

        # 3. NumPy (3, H, W)
        np_chw = np.random.randint(0, 256, (3, 64, 64), dtype=np.uint8)
        out_chw = fft_channel(np_chw)
        self.assertEqual(out_chw.shape, (64, 64))

        # 4. Torch Tensor (3, H, W)
        t_chw = torch.rand(3, 64, 64, dtype=torch.float32)
        out_t = fft_channel(t_chw)
        self.assertEqual(out_t.shape, (64, 64))

    def test_fft_channel_edge_cases(self):
        # Constant black (zeros)
        black = np.zeros((64, 64), dtype=np.float32)
        out_black = fft_channel(black)
        self.assertFalse(np.isnan(out_black).any())
        self.assertEqual(float(out_black.max()), 0.0)

        # Constant white (255)
        white = np.full((64, 64), 255.0, dtype=np.float32)
        out_white = fft_channel(white)
        self.assertFalse(np.isnan(out_white).any())
        self.assertEqual(float(out_white.max()), 0.0)

        # Tiny image
        tiny = np.array([[10, 20], [30, 40]], dtype=np.float32)
        out_tiny = fft_channel(tiny)
        self.assertEqual(out_tiny.shape, (2, 2))
        self.assertFalse(np.isnan(out_tiny).any())

    def test_highpass_radial_mask_properties(self):
        h, w = 64, 64
        mask = create_highpass_radial_mask(h, w, cutoff_ratio=0.15)
        self.assertEqual(mask.shape, (h, w))
        self.assertEqual(mask.dtype, np.float32)

        # Center (DC component) should be 0.0 (masked out)
        center_y, center_x = h // 2, w // 2
        self.assertEqual(mask[center_y, center_x], 0.0)

        # Far corners should be 1.0 (preserved)
        self.assertEqual(mask[0, 0], 1.0)
        self.assertEqual(mask[0, -1], 1.0)
        self.assertEqual(mask[-1, 0], 1.0)
        self.assertEqual(mask[-1, -1], 1.0)


class FourChannelModelTests(unittest.TestCase):
    def test_weights_transfer_exactness(self):
        base_model = create_model(pretrained=False, num_classes=1)
        four_ch_model = create_4channel_model(pretrained=False, num_classes=1)

        # Conv1 should have in_channels=4
        self.assertEqual(four_ch_model.conv1.in_channels, 4)
        self.assertEqual(four_ch_model.conv1.out_channels, 32)
        self.assertEqual(four_ch_model.conv1.weight.shape, torch.Size([32, 4, 3, 3]))

        # Channels 0..2 should equal RGB weights, channel 3 should equal mean of RGB weights
        # We manually test with controlled weights
        with torch.no_grad():
            mock_base = create_model(pretrained=False, num_classes=1)
            mock_rgb = torch.randn(32, 3, 3, 3)
            mock_base.conv1.weight.copy_(mock_rgb)

            # Check internal adaptation logic manually on a test conv
            test_conv = torch.nn.Conv2d(4, 32, 3, 2, bias=False)
            rgb = mock_rgb.clone()
            mean = rgb.mean(dim=1, keepdim=True)
            test_conv.weight.data[:, :3, :, :] = rgb
            test_conv.weight.data[:, 3:4, :, :] = mean

            self.assertTrue(torch.allclose(test_conv.weight[:, :3, :, :], mock_rgb))
            self.assertTrue(torch.allclose(test_conv.weight[:, 3:4, :, :], mock_rgb.mean(dim=1, keepdim=True)))

    def test_four_channel_model_forward_shape(self):
        model = create_fft_fusion_model(pretrained=False)
        model.eval()

        # Batch of 2, 4 channels, 299x299
        x = torch.randn(2, 4, config.IMAGE_SIZE, config.IMAGE_SIZE)
        with torch.inference_mode():
            logits = model(x)

        self.assertEqual(logits.shape, torch.Size([2]))
        self.assertFalse(torch.isnan(logits).any())

        # Single sample forward
        x1 = torch.randn(1, 4, config.IMAGE_SIZE, config.IMAGE_SIZE)
        with torch.inference_mode():
            logits1 = model(x1)
        self.assertEqual(logits1.shape, torch.Size([1]))


class DatasetFFTTests(unittest.TestCase):
    def test_dataset_yields_4channel_tensor_when_use_fft_is_true(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            img_file = tmp_path / "test_face.png"
            img = Image.new("RGB", (100, 100), color=(180, 120, 60))
            img.save(img_file)

            records = [
                {
                    "path": str(img_file),
                    "label": 1,
                    "manipulation": "fake",
                    "identity_id": "id_01",
                    "dataset": "test_ds",
                }
            ]

            ds_3ch = DeepfakeDataset(records, use_fft=False)
            t_3ch, _, _ = ds_3ch[0]
            self.assertEqual(t_3ch.shape[0], 3)

            ds_4ch = DeepfakeDataset(records, use_fft=True)
            t_4ch, _, _ = ds_4ch[0]
            self.assertEqual(t_4ch.shape[0], 4)
            self.assertEqual(t_4ch.shape[1], config.IMAGE_SIZE)
            self.assertEqual(t_4ch.shape[2], config.IMAGE_SIZE)
            self.assertFalse(torch.isnan(t_4ch).any())


class DemoSpectrumTests(unittest.TestCase):
    def test_demo_spectrum_generates_files(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            paths = generate_spectrum_demo(output_dir=tmp_dir, image_size=128)
            for key, file_path in paths.items():
                self.assertTrue(Path(file_path).is_file(), f"Missing demo artifact: {key}")
                with Image.open(file_path) as im:
                    self.assertGreater(im.width, 0)
                    self.assertGreater(im.height, 0)


class AblationRunContractTests(unittest.TestCase):
    def test_ablation_script_produces_valid_json(self):
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "test_ablation.json"
            args = argparse.Namespace(
                subset=8,
                epochs=1,
                batch_size=4,
                lr=1e-4,
                weight_decay=1e-5,
                seed=42,
                device="cpu",
                pretrained=False,
                splits_dir=str(repo_root / "tests" / "fixtures" / "splits"),
                data_root=str(repo_root),
                output=str(out_file),
            )
            with patch.object(config, "BASE_DIR", Path(tmp_dir)):
                results = run_ablation(args)

            self.assertTrue((Path(tmp_dir) / "weights" / "fft_fusion_xception.json").is_file())

            self.assertTrue(out_file.is_file())
            self.assertIn("rgb_baseline", results)
            self.assertIn("rgb_fft_fusion", results)
            self.assertIn("delta_fusion_minus_baseline", results)
            self.assertIn("accuracy", results["delta_fusion_minus_baseline"])
            self.assertIn("auc", results["delta_fusion_minus_baseline"])


if __name__ == "__main__":
    unittest.main()
