from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch

from datasets.ingest import ManifestRecord
from models.xception_model import create_baseline_model
from training.dataset_loader import DeepfakeDataset, _apply_subset, get_dataloaders
from training.overfit_test import run_overfit_test


def _make_record(
    img_path: str,
    *,
    label: int,
    idx: int,
    spectral_path: str = "",
) -> ManifestRecord:
    return ManifestRecord(
        path=img_path,
        label=label,
        label_name="fake" if label == 1 else "real",
        identity_id=f"id_{idx:03d}",
        target_identity_id="",
        dataset="FF++_c23",
        manipulation="Deepfakes" if label == 1 else "original",
        compression="c23",
        source="FaceForensics++",
        license="FF++_research",
        video_id=f"vid_{idx:03d}",
        group_id=f"grp_{idx:03d}",
        spectral_path=spectral_path,
        frame_index=0,
    )


def test_relative_float16_spectral_cache_resolved_and_clamped(tmp_path: Path) -> None:
    rel_img = Path("cache/vid_000/frame_00000_face.png")
    rel_spec = Path("cache/vid_000/frame_00000_fft.npy")
    (tmp_path / rel_img).parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (128, 128, 128)).save(tmp_path / rel_img)

    sentinel = np.full((64, 64), 0.75, dtype=np.float16)
    sentinel[0, 0] = np.float16(-0.05)
    sentinel[0, 1] = np.float16(1.08)
    np.save(tmp_path / rel_spec, sentinel)

    rec = _make_record(str(rel_img), label=0, idx=0, spectral_path=str(rel_spec))
    ds = DeepfakeDataset([rec], data_root=tmp_path, use_fft=True, is_train=False, image_size=64)
    tensor, target, _ = ds[0]

    assert tensor.shape == (4, 64, 64)
    assert target.dtype == torch.float32
    fft_ch = tensor[3]
    assert float(fft_ch.min().item()) >= 0.0
    assert float(fft_ch.max().item()) <= 1.0
    assert abs(float(fft_ch[10, 10].item()) - 0.75) < 1e-3


def test_dataloader_drop_last_prevents_batchnorm_size_1_crash(tmp_path: Path) -> None:
    records: list[ManifestRecord] = []
    for idx in range(17):
        img_p = tmp_path / f"img_{idx:02d}.png"
        Image.new("RGB", (64, 64), (50 + idx * 5, 100, 150)).save(img_p)
        records.append(_make_record(str(img_p), label=idx % 2, idx=idx))

    loaders = get_dataloaders(
        {"train": records, "val": records[:4], "test": records[:4]},
        batch_size=16,
        image_size=64,
        data_root=tmp_path,
        use_fft=False,
    )
    model = create_baseline_model(pretrained=False)
    model.train()
    batch_sizes = [inputs.size(0) for inputs, _, _ in loaders["train"]]
    assert batch_sizes == [16]
    for inputs, _, _ in loaders["train"]:
        out = model(inputs)
        assert out.shape == (16,)


def test_apply_subset_interleaves_real_and_fake_labels() -> None:
    reals = [_make_record(f"r_{i}.png", label=0, idx=i) for i in range(20)]
    fakes = [_make_record(f"f_{i}.png", label=1, idx=100 + i) for i in range(20)]
    sub = _apply_subset({"train": reals + fakes, "val": reals + fakes, "test": reals + fakes}, 40)
    train_labels = [r.label for r in sub["train"]]
    assert train_labels[:4] == [0, 1, 0, 1]


def test_overfit_test_64_frames_and_all_checks_a_to_g(tmp_path: Path, capsys: object) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)

    records: list[ManifestRecord] = []
    for idx in range(32):
        real_arr = rng.integers(10, 80, size=(128, 128, 3), dtype=np.uint8)
        real_arr[:, :, 2] = rng.integers(170, 240, size=(128, 128), dtype=np.uint8)
        r_path = img_dir / f"real_{idx:02d}.png"
        Image.fromarray(real_arr, mode="RGB").save(r_path)
        records.append(_make_record(str(r_path), label=0, idx=idx))

        fake_arr = rng.integers(10, 80, size=(128, 128, 3), dtype=np.uint8)
        fake_arr[:, :, 0] = rng.integers(170, 240, size=(128, 128), dtype=np.uint8)
        f_path = img_dir / f"fake_{idx:02d}.png"
        Image.fromarray(fake_arr, mode="RGB").save(f_path)
        records.append(_make_record(str(f_path), label=1, idx=100 + idx))

    out_json = tmp_path / "overfit_test.json"
    report = run_overfit_test(
        records,
        data_root=img_dir,
        per_class=32,
        max_steps=60,
        batch_size=16,
        lr=1e-3,
        image_size=128,
        seed=42,
        device="cpu",
        pretrained=False,
        target_loss=0.05,
        output_path=out_json,
    )

    assert out_json.is_file()
    assert report["overfit_reached"] is True
    assert report["final_train_accuracy"] == 1.0
    assert report["final_train_loss"] <= 0.05
    for check_key in (
        "a_labels",
        "b_loss",
        "c_normalization",
        "d_gradients_and_updates",
        "e_optimizer_scheduler_mode",
        "f_model_head",
        "g_dataloader_order",
    ):
        assert report["checks"][check_key]["passed"] is True, check_key
    assert report["passed"] is True
    captured = capsys.readouterr()
    compact_lines = [ln for ln in captured.out.splitlines() if ln.startswith("COMPACT_OVERFIT_JSON=")]
    assert len(compact_lines) == 1
    import json
    compact = json.loads(compact_lines[0].split("=", 1)[1])
    assert compact["final_train_accuracy"] == 1.0
    assert compact["final_train_loss"] <= 0.05
