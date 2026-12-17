# Results Summary

No synthetic fixture metrics are included in this table.

Legacy synthetic-fixture outputs (`baseline.json`, `ablation_fft.json`, `hybrid.json`, `cross_dataset.csv`, and associated plots) have been quarantined to `tests/fixtures/legacy_synthetic_results/`.

| Stage | Dataset / Source | Status | Artifact | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Phase 1 Real Data Pipeline | `data/raw/manifest.csv` | Pending real input data | `splits/split_summary.json` | Run `python -m datasets.phase1_pipeline --raw-manifest data/raw/manifest.csv` once real videos and manifest are supplied. |
| Phase 2 Real Baseline | Held-out real splits | Pending Phase 1 splits | `results/real_baseline_xception.json` | Executed after Phase 1 real splits pass (`>= 100` videos/class/split). |
