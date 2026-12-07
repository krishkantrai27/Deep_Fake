"""Training entry point for EfficientNet-B4+FFT 4-channel baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import config
from training.train_baselines import load_strict_splits, parse_args, train_single_baseline


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    splits = load_strict_splits(
        args.splits_dir,
        data_root=args.data_root,
        min_videos_per_class=args.min_videos_per_class,
    )
    payload = train_single_baseline(
        "efficientnet_b4_fft",
        splits,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=args.device,
        image_size=args.image_size,
        pretrained=args.pretrained,
        workers=args.workers,
        data_root=args.data_root,
        weights_dir=args.weights_dir,
        results_dir=args.results_dir,
        enforce_sanity_gate=not args.allow_chance_auc,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
