"""Phase 2.1 overfit diagnostic test on 64 real-cache frames (32 real, 32 fake)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

import config
from datasets.ingest import ManifestRecord, load_manifest
from models.xception_model import create_baseline_model
from training.augmentation import get_tensor_transforms, get_val_pil_transforms
from training.dataset_loader import DeepfakeDataset, get_dataloaders
from training.losses import compute_pos_weight, get_weighted_bce_loss
from utils.seed import set_seed

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def select_balanced_overfit_frames(
    records: Sequence[ManifestRecord],
    *,
    per_class: int = 32,
) -> list[ManifestRecord]:
    """Select exact per_class real and per_class fake frames sorted by label."""
    reals = [rec for rec in records if int(rec.label) == 0]
    fakes = [rec for rec in records if int(rec.label) == 1]
    if len(reals) < per_class or len(fakes) < per_class:
        raise ValueError(
            f"Overfit test requires at least {per_class} real and {per_class} fake frames; "
            f"found real={len(reals)}, fake={len(fakes)}."
        )
    return reals[:per_class] + fakes[:per_class]


def _block_group_name(param_name: str) -> str:
    parts = param_name.split(".")
    if len(parts) >= 2 and parts[0] == "backbone":
        return parts[1]
    return parts[0]


def _disable_all_dropout(model: nn.Module) -> None:
    if hasattr(model, "drop_rate"):
        setattr(model, "drop_rate", 0.0)
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = 0.0
        if hasattr(mod, "drop_rate"):
            setattr(mod, "drop_rate", 0.0)


def _check_a_labels(
    train_records: Sequence[ManifestRecord],
    train_loader: DataLoader,
) -> dict[str, Any]:
    manifest_real = sum(1 for r in train_records if int(r.label) == 0)
    manifest_fake = sum(1 for r in train_records if int(r.label) == 1)
    dtypes: set[str] = set()
    values: set[int] = set()
    seen_real = 0
    seen_fake = 0
    for _, targets, _ in train_loader:
        dtypes.add(str(targets.dtype))
        for val in targets.view(-1).tolist():
            iv = int(round(float(val)))
            values.add(iv)
            if iv == 0:
                seen_real += 1
            else:
                seen_fake += 1
    passed = (
        dtypes == {"torch.float32"}
        and values.issubset({0, 1})
        and seen_real == manifest_real
        and seen_fake == manifest_fake
    )
    res = {
        "passed": passed,
        "dtypes": sorted(dtypes),
        "unique_values": sorted(values),
        "manifest_counts": {"real": manifest_real, "fake": manifest_fake},
        "loader_counts": {"real": seen_real, "fake": seen_fake},
    }
    logger.info("Check (a) labels: %s", res)
    return res


def _check_b_loss(
    model: nn.Module,
    criterion: nn.Module,
    sample_inputs: torch.Tensor,
    sample_targets: torch.Tensor,
    train_labels: Sequence[int],
) -> dict[str, Any]:
    with torch.no_grad():
        logits = model(sample_inputs).reshape(-1)
    is_bce_logits = isinstance(criterion, nn.BCEWithLogitsLoss)
    probs_manual = torch.sigmoid(logits)
    loss_val = float(criterion(logits, sample_targets.reshape(-1)).item())

    pw_minority_pos = compute_pos_weight([0] * 80 + [1] * 20)
    pw_minority_neg = compute_pos_weight([0] * 20 + [1] * 80)
    pw_balanced = compute_pos_weight(train_labels)
    pos_weight_ok = (
        pw_minority_pos > 1.0
        and abs(pw_minority_pos - 4.0) < 1e-6
        and pw_minority_neg < 1.0
        and abs(pw_minority_neg - 0.25) < 1e-6
        and abs(pw_balanced - 1.0) < 1e-6
    )

    unbounded_or_unclamped = not (
        isinstance(getattr(model, "backbone", None), nn.Sequential)
        and isinstance(getattr(model.backbone, "__getitem__", None), nn.Sigmoid)
    )
    has_no_sigmoid_module = not any(isinstance(m, nn.Sigmoid) for m in model.modules())

    passed = (
        is_bce_logits
        and pos_weight_ok
        and has_no_sigmoid_module
        and unbounded_or_unclamped
        and torch.isfinite(torch.tensor(loss_val)).item()
        and torch.all((probs_manual >= 0.0) & (probs_manual <= 1.0)).item()
    )
    res = {
        "passed": bool(passed),
        "criterion_type": type(criterion).__name__,
        "pos_weight_balanced": pw_balanced,
        "pos_weight_minority_pos_check": pw_minority_pos,
        "pos_weight_minority_neg_check": pw_minority_neg,
        "no_sigmoid_before_bce": has_no_sigmoid_module,
        "sample_loss": round(loss_val, 6),
    }
    logger.info("Check (b) loss: %s", res)
    return res


def _check_c_normalization(
    train_records: Sequence[ManifestRecord],
    sample_inputs: torch.Tensor,
    *,
    data_root: Path,
    image_size: int,
) -> dict[str, Any]:
    rgb_mean = [round(float(sample_inputs[:, c].mean().item()), 4) for c in range(3)]
    rgb_std = [round(float(sample_inputs[:, c].std().item()), 4) for c in range(3)]
    rgb_min = float(sample_inputs.min().item())
    rgb_max = float(sample_inputs.max().item())

    tensor_tf = get_tensor_transforms()
    pil_tf = get_val_pil_transforms(image_size=image_size)
    black_t = tensor_tf(pil_tf(Image.new("RGB", (32, 32), (0, 0, 0))))
    white_t = tensor_tf(pil_tf(Image.new("RGB", (32, 32), (255, 255, 255))))
    probe_min = float(black_t.min().item())
    probe_max = float(white_t.max().item())
    single_norm_probe_ok = abs(probe_min - (-2.1179)) < 0.02 and abs(probe_max - 2.6400) < 0.02
    imagenet_once_ok = rgb_min >= -3.5 and rgb_max <= 3.5 and single_norm_probe_ok

    fft_ds = DeepfakeDataset(
        train_records[:8],
        data_root=data_root,
        use_fft=True,
        is_train=False,
        image_size=image_size,
    )
    fft_vals = [fft_ds[i][0][3] for i in range(len(fft_ds))]
    fft_stack = torch.stack(fft_vals)
    fft_min = float(fft_stack.min().item())
    fft_max = float(fft_stack.max().item())
    fft_ok = torch.all(torch.isfinite(fft_stack)).item() and fft_min >= -1e-6 and fft_max <= 1.0 + 1e-6

    passed = bool(imagenet_once_ok and fft_ok)
    res = {
        "passed": passed,
        "rgb_batch_mean": rgb_mean,
        "rgb_batch_std": rgb_std,
        "rgb_range": [round(rgb_min, 4), round(rgb_max, 4)],
        "probe_black_min": round(probe_min, 4),
        "probe_white_max": round(probe_max, 4),
        "single_norm_probe_ok": single_norm_probe_ok,
        "fft_range": [round(fft_min, 4), round(fft_max, 4)],
        "fft_finite_in_0_1": bool(fft_ok),
    }
    logger.info("Check (c) normalization: %s", res)
    return res


def _check_e_optimizer_scheduler_mode(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> dict[str, Any]:
    opt_param_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    model_params = list(model.parameters())
    all_params_included = all(id(p) in opt_param_ids for p in model_params)
    all_trainable = all(p.requires_grad for p in model_params)
    bn_eval = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, nn.BatchNorm2d) and not mod.training
    ]
    current_lrs = [float(group["lr"]) for group in optimizer.param_groups]
    lr_positive = all(lr_val > 0.0 for lr_val in current_lrs)
    passed = all_params_included and all_trainable and model.training and len(bn_eval) == 0 and lr_positive
    res = {
        "passed": passed,
        "model_param_tensors": len(model_params),
        "optimizer_param_tensors": len(opt_param_ids),
        "all_trainable": all_trainable,
        "model_training": model.training,
        "bn_modules_in_eval": len(bn_eval),
        "current_lrs": current_lrs,
    }
    logger.info("Check (e) optimizer/scheduler/mode: %s", res)
    return res


def _check_f_model_head(
    model: nn.Module,
    sample_inputs: torch.Tensor,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    with torch.no_grad():
        logits = model(sample_inputs)
    if was_training:
        model.train()

    shape_ok = tuple(logits.shape) == (sample_inputs.size(0),)
    backbone = getattr(model, "backbone", model)
    head = getattr(backbone, "fc", None)
    head_is_linear = isinstance(head, nn.Linear)
    no_clamp_activation = not any(isinstance(m, (nn.Sigmoid, nn.Tanh, nn.Hardtanh)) for m in model.modules())
    logit_vals = [float(v) for v in logits.detach().cpu().flatten().tolist()]
    logit_std = statistics.pstdev(logit_vals) if len(logit_vals) > 1 else 0.0
    passed = shape_ok and head_is_linear and no_clamp_activation and logit_std > 0.0
    res = {
        "passed": passed,
        "output_shape": list(logits.shape),
        "head_type": type(head).__name__ if head is not None else "missing",
        "no_clamp_or_sigmoid": no_clamp_activation,
        "initial_logit_std": round(logit_std, 6),
    }
    logger.info("Check (f) model head: %s", res)
    return res


def _check_g_dataloader_order(
    train_records: Sequence[ManifestRecord],
    data_root: Path,
    image_size: int,
    batch_size: int,
) -> dict[str, Any]:
    loaders = get_dataloaders(
        {"train": list(train_records), "val": list(train_records)},
        batch_size=min(16, len(train_records), batch_size),
        num_workers=0,
        image_size=image_size,
        data_root=data_root,
        use_fft=False,
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    train_shuffled = isinstance(train_loader.sampler, RandomSampler)
    eval_sequential = isinstance(val_loader.sampler, SequentialSampler)

    first_batch_labels: list[int] = []
    for _, targets, _ in train_loader:
        first_batch_labels = [int(round(float(t))) for t in targets.view(-1).tolist()]
        break

    mixed_first_batch = len(set(first_batch_labels)) == 2 if len(first_batch_labels) >= 2 else True
    passed = train_shuffled and eval_sequential and mixed_first_batch
    res = {
        "passed": passed,
        "train_sampler": type(train_loader.sampler).__name__,
        "val_sampler": type(val_loader.sampler).__name__,
        "first_train_batch_labels": first_batch_labels,
        "first_batch_mixed_classes": mixed_first_batch,
    }
    logger.info("Check (g) dataloader order: %s", res)
    return res


def run_overfit_test(
    records: Sequence[ManifestRecord],
    *,
    data_root: str | Path = config.BASE_DIR,
    per_class: int = 32,
    max_steps: int = 200,
    batch_size: int = 16,
    lr: float = 1e-4,
    image_size: int = 299,
    seed: int = config.SEED,
    device: str = config.DEVICE,
    pretrained: bool = False,
    target_loss: float = 0.05,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run 64-frame Xception RGB overfit diagnostic and checks (a)-(g)."""
    set_seed(seed, deterministic=True)
    torch_device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    root_path = Path(data_root)

    selected = select_balanced_overfit_frames(records, per_class=per_class)
    dataset = DeepfakeDataset(
        selected,
        data_root=root_path,
        use_fft=False,
        is_train=False,
        image_size=image_size,
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        generator=gen,
        num_workers=0,
    )

    model = create_baseline_model(pretrained=pretrained).to(torch_device)
    _disable_all_dropout(model)
    model.train()

    train_labels = [int(r.label) for r in selected]
    pos_weight = compute_pos_weight(train_labels)
    criterion = get_weighted_bce_loss(pos_weight=pos_weight, device=torch_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    first_inputs, first_targets, _ = next(iter(train_loader))
    first_inputs = first_inputs.to(torch_device)
    first_targets = first_targets.to(torch_device)

    checks: dict[str, Any] = {}
    checks["a_labels"] = _check_a_labels(selected, train_loader)
    checks["b_loss"] = _check_b_loss(model, criterion, first_inputs, first_targets, train_labels)
    checks["c_normalization"] = _check_c_normalization(
        selected,
        first_inputs.cpu(),
        data_root=root_path,
        image_size=image_size,
    )
    checks["e_optimizer_scheduler_mode"] = _check_e_optimizer_scheduler_mode(model, optimizer)
    checks["f_model_head"] = _check_f_model_head(model, first_inputs)
    checks["g_dataloader_order"] = _check_g_dataloader_order(
        selected,
        root_path,
        image_size,
        batch_size,
    )

    initial_weights = {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
    }

    step_1_block_grad_norms: dict[str, float] = {}
    step_10_weight_delta: dict[str, Any] = {"checked": False}
    step = 0
    history: list[dict[str, Any]] = []
    final_loss = float("inf")
    final_acc = 0.0

    while step < max_steps:
        for inputs, targets, _ in train_loader:
            if step >= max_steps:
                break
            step += 1
            model.train()
            inputs = inputs.to(torch_device)
            targets = targets.to(torch_device).reshape(-1)
            optimizer.zero_grad()
            logits = model(inputs).reshape(-1)
            loss = criterion(logits, targets)
            loss.backward()

            if step == 1:
                block_sq: dict[str, float] = defaultdict(float)
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        block_sq[_block_group_name(name)] += float(param.grad.detach().pow(2).sum().item())
                step_1_block_grad_norms = {
                    blk: round(val ** 0.5, 8) for blk, val in sorted(block_sq.items())
                }
                logger.info("Step 1 grad norms per block: %s", step_1_block_grad_norms)

            optimizer.step()

            if step == 10:
                max_delta = 0.0
                total_sq = 0.0
                for name, param in model.named_parameters():
                    diff = (param.detach().cpu() - initial_weights[name]).abs()
                    cur_max = float(diff.max().item())
                    if cur_max > max_delta:
                        max_delta = cur_max
                    total_sq += float(diff.pow(2).sum().item())
                step_10_weight_delta = {
                    "checked": True,
                    "max_abs_delta": round(max_delta, 8),
                    "l2_delta": round(total_sq ** 0.5, 8),
                    "parameters_updated": max_delta > 0.0,
                }
                logger.info("Step 10 weight delta: %s", step_10_weight_delta)

            if step == 1 or step % 10 == 0 or step == max_steps:
                model.eval()
                eval_loss_sum = 0.0
                correct = 0
                total = 0
                eval_loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=False)
                with torch.inference_mode():
                    for ev_in, ev_tgt, _ in eval_loader:
                        ev_in = ev_in.to(torch_device)
                        ev_tgt = ev_tgt.to(torch_device).reshape(-1)
                        ev_logits = model(ev_in).reshape(-1)
                        ev_loss = criterion(ev_logits, ev_tgt)
                        eval_loss_sum += float(ev_loss.item()) * ev_in.size(0)
                        preds = (torch.sigmoid(ev_logits) >= 0.5).to(dtype=ev_tgt.dtype)
                        correct += int((preds == ev_tgt).sum().item())
                        total += ev_in.size(0)
                final_loss = eval_loss_sum / max(total, 1)
                final_acc = correct / max(total, 1)
                history.append({"step": step, "train_loss": round(final_loss, 6), "train_acc": round(final_acc, 4)})
                model.train()
                if final_acc >= 1.0 - 1e-6 and final_loss <= target_loss:
                    break
        if final_acc >= 1.0 - 1e-6 and final_loss <= target_loss:
            break

    grads_nonzero = bool(step_1_block_grad_norms) and all(v > 0.0 for v in step_1_block_grad_norms.values())
    updated_ok = bool(step_10_weight_delta.get("parameters_updated", False)) if step >= 10 else True
    checks["d_gradients_and_updates"] = {
        "passed": grads_nonzero and updated_ok,
        "step_1_block_grad_norms": step_1_block_grad_norms,
        "all_blocks_nonzero_grad": grads_nonzero,
        "step_10_weight_delta": step_10_weight_delta,
    }

    overfit_ok = final_acc >= 0.9999 and final_loss <= target_loss
    all_checks_passed = all(bool(item["passed"]) for item in checks.values())
    passed = overfit_ok and all_checks_passed

    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "overfit_reached": overfit_ok,
        "steps_run": step,
        "final_train_loss": round(final_loss, 6),
        "final_train_accuracy": round(final_acc, 6),
        "config": {
            "num_frames": len(selected),
            "per_class": per_class,
            "max_steps": max_steps,
            "batch_size": batch_size,
            "lr": lr,
            "image_size": image_size,
            "seed": seed,
            "device": str(torch_device),
            "pretrained": pretrained,
            "dropout": 0.0,
            "augmentation": "none",
        },
        "checks": checks,
        "history": history,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    compact_summary = {
        "passed": passed,
        "overfit_reached": overfit_ok,
        "steps_run": step,
        "final_train_accuracy": round(final_acc, 6),
        "final_train_loss": round(final_loss, 6),
        "checks": {key: bool(val["passed"]) for key, val in checks.items()},
    }
    print("COMPACT_OVERFIT_JSON=" + json.dumps(compact_summary, separators=(",", ":")))
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 64-frame real-cache Xception RGB overfit diagnostic.")
    parser.add_argument("--train-csv", type=Path, default=config.SPLITS_DIR / "train.csv")
    parser.add_argument("--data-root", type=Path, default=config.BASE_DIR)
    parser.add_argument("--per-class", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=299)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--device", type=str, default=config.DEVICE)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--target-loss", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=config.RESULTS_DIR / "overfit_test.json")
    args = parser.parse_args(argv)

    if not args.train_csv.is_file():
        raise FileNotFoundError(
            f"Missing training split CSV for overfit test: {args.train_csv}. Run Phase 1 real cache + split pipeline first."
        )
    records = load_manifest(args.train_csv, data_root=args.data_root, verify_files_exist=True)
    report = run_overfit_test(
        records,
        data_root=args.data_root,
        per_class=args.per_class,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        image_size=args.image_size,
        seed=args.seed,
        device=args.device,
        pretrained=args.pretrained,
        target_loss=args.target_loss,
        output_path=args.output,
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
