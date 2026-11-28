"""Phase 6: Train the Temporal BiLSTM + Attention Hybrid model.

CLI:
    python -m training.train_hybrid [options]

Integrates with the existing training ecosystem:
    - build_or_load_splits() for identity-disjoint data
    - SequenceDataset / get_sequence_dataloaders() for (T, 4, H, W) batches
    - WeightedBCEWithLogitsLoss
    - evaluate_hybrid() producing the same metrics dict as evaluate_baseline()
    - Saves: results/hybrid.json, weights/hybrid.pth, weights/hybrid.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

import config
from datasets.sequence import SequenceDataset, get_sequence_dataloaders
from models.hybrid import HybridModel, create_hybrid_model, default_sequence_length
from training.dataset_loader import build_or_load_splits
from training.evaluation import evaluate_baseline  # reuse for flat-batch evaluation
from training.losses import compute_pos_weight, get_weighted_bce_loss
from training.metrics import compute_all_metrics, save_baseline_results
from utils.seed import set_seed


# ---------------------------------------------------------------------------
# Hybrid evaluation loop (sequences -> scalar logits)
# ---------------------------------------------------------------------------
def evaluate_hybrid(
    model: HybridModel,
    loader: torch.utils.data.DataLoader | None,
    *,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> dict[str, Any]:
    """Evaluate HybridModel on a DataLoader of sequence batches.

    Returns the same schema as evaluate_baseline():
        loss, metrics, logits, probabilities, labels
    """
    if loader is None or len(loader) == 0:
        return {"loss": 0.0, "metrics": {}, "logits": [], "probabilities": [], "labels": []}

    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_logits: list[float] = []
    all_probs: list[float] = []
    all_labels: list[int] = []
    all_manips: list[str] = []

    with torch.no_grad():
        for frames, targets, metas in loader:
            frames = frames.to(device)    # (B, T, 4, H, W)
            targets = targets.to(device)  # (B,)

            logits, _attn = model(frames)  # (B, 1), (B, T)
            logits = logits.squeeze(-1)    # (B,)

            if criterion is not None:
                loss = criterion(logits, targets)
                total_loss += float(loss.item())
                n_batches += 1

            probs = torch.sigmoid(logits).cpu().tolist()
            lbls = targets.cpu().int().tolist()
            lgs = logits.cpu().tolist()

            all_probs.extend(probs if isinstance(probs, list) else [probs])
            all_labels.extend(lbls if isinstance(lbls, list) else [lbls])
            all_logits.extend(lgs if isinstance(lgs, list) else [lgs])
            # metadata
            if isinstance(metas, dict):
                manips = metas.get("manipulation", [])
                if isinstance(manips, (list, tuple)):
                    all_manips.extend(manips)
                else:
                    all_manips.extend([str(manips)] * len(lbls if isinstance(lbls, list) else [lbls]))

    avg_loss = total_loss / max(n_batches, 1)
    metrics: dict[str, Any] = {}
    if all_probs and len(set(all_labels)) >= 2:
        metrics = compute_all_metrics(
            all_probs, all_labels,
            manipulations=all_manips if all_manips else None,
        )
    elif all_probs:
        total = len(all_labels)
        correct = sum(int(p >= 0.5) == y for p, y in zip(all_probs, all_labels))
        metrics = {
            "accuracy": round(correct / total, 4) if total else 0.0,
            "auc": 0.5,
            "eer": 0.5,
            "sample_counts": {
                "total": total,
                "real": sum(1 for y in all_labels if y == 0),
                "fake": sum(1 for y in all_labels if y == 1),
            },
        }

    return {
        "loss": round(avg_loss, 6),
        "metrics": metrics,
        "logits": all_logits,
        "probabilities": all_probs,
        "labels": all_labels,
    }


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------
def train_hybrid(args: argparse.Namespace) -> dict[str, Any]:
    """End-to-end Phase 6 training, evaluation, and serialization."""
    set_seed(args.seed)
    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    seq_len = default_sequence_length(device)
    print(
        f"[Phase 6 Hybrid] device={device}  seq_len={seq_len}  seed={args.seed}"
    )

    # Build / load identity-disjoint splits
    splits = build_or_load_splits(
        splits_dir=args.splits_dir,
        manifest_path=args.manifest,
        data_root=args.data_root,
        subset=args.subset,
        seed=args.seed,
    )
    print(
        f"[Phase 6 Hybrid] Splits: "
        f"train={len(splits.get('train', []))}  "
        f"val={len(splits.get('val', []))}  "
        f"test={len(splits.get('test', []))}"
    )

    # Sequence DataLoaders
    loaders = get_sequence_dataloaders(
        splits,
        seq_len=seq_len,
        batch_size=args.batch_size,
        num_workers=args.workers,
        image_size=args.image_size,
        data_root=args.data_root,
    )
    print(
        f"[Phase 6 Hybrid] Seq windows: "
        f"train={len(loaders['train'].dataset) if 'train' in loaders else 0}  "
        f"val={len(loaders['val'].dataset) if 'val' in loaders else 0}  "
        f"test={len(loaders['test'].dataset) if 'test' in loaders else 0}"
    )

    # Model
    model = create_hybrid_model(pretrained=args.pretrained)
    model.to(device)

    # Loss
    train_labels = [r.label for r in splits.get("train", [])]
    pos_weight = compute_pos_weight(train_labels) if train_labels else 1.0
    criterion = get_weighted_bce_loss(pos_weight=pos_weight, device=device)
    print(f"[Phase 6 Hybrid] pos_weight={pos_weight:.4f}")

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=1e-6
    )

    best_val_auc = -1.0
    best_epoch = 1
    best_state: dict[str, Any] = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    train_loader = loaders.get("train")
    val_loader = loaders.get("val")

    # Training loop
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        if train_loader is not None:
            for frames, targets, _meta in train_loader:
                frames = frames.to(device)    # (B, T, 4, H, W)
                targets = targets.to(device)  # (B,)

                optimizer.zero_grad()
                logits, _attn = model(frames)  # (B, 1)
                logits = logits.squeeze(-1)    # (B,)

                loss = criterion(logits, targets)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

                epoch_loss += float(loss.item())
                n_batches += 1

        scheduler.step()
        avg_train_loss = epoch_loss / max(n_batches, 1)

        val_eval = evaluate_hybrid(model, val_loader, device=device, criterion=criterion)
        val_auc = val_eval["metrics"].get("auc", 0.5)

        print(
            f"Epoch [{epoch}/{args.epochs}] "
            f"Train Loss: {avg_train_loss:.4f}  "
            f"Val Loss: {val_eval['loss']:.4f}  "
            f"Val AUC: {val_auc:.4f}  "
            f"Val Acc: {val_eval['metrics'].get('accuracy', 0.0):.4f}"
        )

        if val_auc >= best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Restore best weights
    model.load_state_dict(best_state)

    # Final test evaluation
    test_loader = loaders.get("test")
    test_eval = evaluate_hybrid(model, test_loader, device=device, criterion=criterion)
    test_metrics = test_eval["metrics"]
    test_metrics["train_loss_last_epoch"] = avg_train_loss if n_batches > 0 else 0.0
    test_metrics["val_loss_best"] = val_eval["loss"]
    test_metrics["best_epoch"] = best_epoch
    print(f"\n[Phase 6 Test Metrics]\n{json.dumps(test_metrics, indent=2)}")

    # Save results/hybrid.json
    results_path = Path(args.results_json)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    print(f"[Phase 6 Hybrid] Results saved to: {results_path}")

    # Save checkpoint weights/hybrid.pth
    ckpt_path = Path(args.output)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "phase": 6,
        "architecture": "HybridBiLSTMAttention",
        "backbone": "legacy_xception_4ch",
        "seq_len": seq_len,
        "bilstm_hidden": 256,
        "bilstm_layers": 2,
        "dropout": 0.4,
        "model_state_dict": best_state,
        "best_epoch": best_epoch,
        "validation_auc": float(max(best_val_auc, 0.5)),
        "metrics": test_metrics,
        "training": {
            "seed": args.seed,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "device": str(device),
            "subset": args.subset,
        },
    }
    torch.save(checkpoint, ckpt_path)
    print(f"[Phase 6 Hybrid] Checkpoint saved to: {ckpt_path}")

    # Sidecar JSON
    sidecar_path = Path(args.sidecar) if args.sidecar else ckpt_path.with_suffix(".json")
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path.write_text(
        json.dumps(
            {
                "checkpoint": str(ckpt_path.resolve()),
                "phase": 6,
                "architecture": "HybridBiLSTMAttention",
                "seq_len": seq_len,
                "date": datetime.now(timezone.utc).isoformat(),
                "metrics": test_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Phase 6 Hybrid] Sidecar JSON saved to: {sidecar_path}")

    return {
        "checkpoint": str(ckpt_path),
        "sidecar": str(sidecar_path),
        "results_json": str(results_path),
        "metrics": test_metrics,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 6: Train Temporal BiLSTM + Attention Hybrid")
    p.add_argument("--data-root", type=Path, default=config.BASE_DIR)
    p.add_argument("--splits-dir", type=Path, default=config.SPLITS_DIR)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--output", type=Path, default=config.WEIGHTS_DIR / "hybrid.pth")
    p.add_argument("--sidecar", type=Path, default=config.WEIGHTS_DIR / "hybrid.json")
    p.add_argument("--results-json", type=Path, default=config.RESULTS_DIR / "hybrid.json")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--subset", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--pretrained", action="store_true")
    return p.parse_args(argv)


def main() -> int:
    args = parse_args()
    train_hybrid(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
