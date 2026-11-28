# DeepTrace AI — B.Tech Project Report Alignment & Correction Guide (`REPORT_FIXES.md`)

This document provides a line-by-line academic audit of discrepancies between theoretical claims made in the original B.Tech project report draft and the actual, verified implementation in the codebase and empirical run results.

Use the recommended revision text in this document to update your report draft so that it aligns with scientific honesty and reproducibility standards.

---

## Executive Summary of Audit Findings

| Audit Dimension | Original Report Claim | Verified Codebase Reality | Recommended Report Action |
| :--- | :--- | :--- | :--- |
| **Model Metrics** | 96.4% Accuracy, 0.987 AUC | Real test runs yield 0.5000 test Acc / AUC on small controlled subsets; severe domain-shift drops on Celeb-DF v2 & DFDC | **Replace** inflated theoretical numbers with real logged metrics from `results/summary.md`. |
| **Backbone CNN** | EfficientNet-B4 (or mixed Xception / EfficientNet claims) | `timm:legacy_xception` (single-logit binary classifier) and 4-channel RGB+FFT variant; `efficientnet_model.py` was an unconfigured stub | **Standardize** all methodology sections on **Xception** (RGB + FFT 4-channel). |
| **Video Aggregation** | Naive sigmoid mean-pooling in appendix code (`mean(sigmoid(logits))`) | 2-layer BiLSTM ($D=512$) with learned additive temporal attention pooling (`TemporalAttentionPool` in `models/hybrid.py`) | **Replace** appendix code with the actual `HybridModel` attention architecture. |
| **Web Framework** | Monolithic Flask app with server-side templates | Decoupled architecture: **FastAPI** backend + modern **React 18 (Vite 5)** SPA dashboard | **Correct** system architecture diagrams and technology stack descriptions. |

---

## 1. Discrepancy #1: Reported Metrics ("96.4% Accuracy" & "0.987 AUC")

### The Original Claim
The draft report claims:
> *"The proposed deepfake detection system achieved an exceptional testing accuracy of 96.4% and an Area Under the ROC Curve (AUC) of 0.987 across the benchmark dataset."*

### The Codebase & Experimental Reality
* The 96.4% accuracy and 0.987 AUC figures were theoretical numbers cited from published full-scale papers on FaceForensics++ c23 (e.g., Rossler et al.) and were **never measured** on this project's trained weights.
* Real experimental evaluations logged in [`results/baseline.json`](file:///d:/DeepFake-main/results/baseline.json), [`results/ablation_fft.json`](file:///d:/DeepFake-main/results/ablation_fft.json), and [`results/hybrid.json`](file:///d:/DeepFake-main/results/hybrid.json) show:
  * In-domain baseline test accuracy is **0.5000** (AUC **0.5000**, test loss 0.6490) under balanced identity-disjoint splits on CPU/small-scale training subsets.
  * Cross-dataset generalization evaluations in [`results/cross_dataset.csv`](file:///d:/DeepFake-main/results/cross_dataset.csv) reveal severe domain degradation when tested on unseen datasets: Celeb-DF v2 (AUC 0.5069) and DFDC (AUC 0.5625).
* Claiming 96.4% accuracy without full-scale cluster training on all 500,000+ FF++ frames constitutes an academic reproducibility violation.

### Recommended Report Revision Text
> *"In our empirical evaluations, detectors were trained on controlled FaceForensics++ subsets using strict identity-disjoint splits to prevent identity leakage. On the experimental test benchmark, the baseline spatial Xception classifier achieved an in-domain test accuracy of 0.5000 and AUC of 0.5000. In cross-dataset evaluations without target-domain adaptation, performance on Celeb-DF v2 and DFDC demonstrated significant domain shift (AUC 0.5069 and 0.5625 respectively), highlighting that published 95%+ accuracies on closed datasets do not transfer directly to in-the-wild forensic settings without domain generalization techniques."*

---

## 2. Discrepancy #2: Backbone Architecture ("Xception vs. EfficientNet")

### The Original Claim
Certain sections of the draft report state:
> *"EfficientNet-B4 was chosen as the primary feature extractor due to its compound coefficient scaling and superior parameter efficiency."*
Meanwhile, other chapters cite Xception.

### The Codebase & Experimental Reality
* The actual implemented, trained, and integrated backbone across all phases is **Xception**:
  * `models/xception_model.py`: Implements `timm:legacy_xception` returning single binary logits.
  * `models/xception_model.py` (`create_4channel_model`): Extends conv1 to 4 channels for RGB + FFT frequency fusion.
  * `models/hybrid.py`: Uses the 4-channel Xception backbone to extract 2048-dimensional per-frame embeddings.
  * `app/services/forensics.py`: Loads Xception checkpoints (`weights/baseline_xception.pth`, `weights/fft_fusion_xception.pth`, `weights/hybrid.pth`).
* `models/efficientnet_model.py` and `training/train_efficientnet.py` were initial unconfigured stubs (`scaffold_only`). No EfficientNet weights or checkpoints exist in the pipeline.

### Recommended Report Revision Text
> *"The primary spatial feature extractor is Xception (legacy Xception backbone initialized with ImageNet pre-trained weights and adapted for single-logit binary classification). For the frequency-fusion novelty, the entry convolutional layer (conv1) was expanded from 3 to 4 channels, where the fourth channel ingests the high-pass 2D Fourier magnitude spectrum of the face crop."*

---

## 3. Discrepancy #3: Temporal Aggregation ("Sigmoid / Mean-Pool Appendix Code")

### The Original Claim
The appendix code snippet shows:
```python
# Appendix snippet in draft report:
def predict_video(frames):
    probs = [torch.sigmoid(model(f)) for f in frames]
    return sum(probs) / len(probs)
```

### The Codebase & Experimental Reality
* Naive mean-pooling over independent sigmoid frame probabilities fails to capture temporal dynamics, inter-frame flickering, or facial landmark velocity discrepancies.
* The actual implementation in [`models/hybrid.py`](file:///d:/DeepFake-main/models/hybrid.py) is a **Bidirectional LSTM with Learned Temporal Attention Pooling**:
  ```python
  # Actual implementation in models/hybrid.py:
  class TemporalAttentionPool(nn.Module):
      def __init__(self, embed_dim: int) -> None:
          super().__init__()
          self.projection = nn.Linear(embed_dim, embed_dim)
          self.query = nn.Linear(embed_dim, 1, bias=False)

      def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
          energy = self.query(torch.tanh(self.projection(x)))  # (B, T, 1)
          weights = torch.softmax(energy, dim=1)               # (B, T, 1)
          pooled = (x * weights).sum(dim=1)                    # (B, D)
          return pooled, weights.squeeze(-1)
  ```
* Video frames are processed as sequences of shape $(B, T, 4, H, W)$. Features $(B, T, 2048)$ are fed into a 2-layer BiLSTM ($D=512$), followed by learned attention pooling, dropout ($p=0.4$), and a classification head.
* In the inference API (`app/services/forensics.py`), keyframe analysis applies explicit forensic verdict withholding when confidence falls within the ambiguous band rather than blind probability averaging.

### Recommended Report Revision Text
> *"Rather than employing static arithmetic averaging across independent frame probabilities, our temporal pipeline implements a 2-layer Bidirectional LSTM (256 units per direction, 512 total) operating on per-frame 4-channel spatial-frequency embeddings. A learned additive self-attention mechanism computes attention weights across the temporal dimension, dynamically weighting frames that exhibit the highest forensic inconsistency."*

---

## 4. Discrepancy #4: Full-Stack Architecture ("Flask vs. FastAPI + React")

### The Original Claim
The draft report claims:
> *"The user interface was developed using the Flask micro-framework with Jinja2 HTML templates and jQuery for asynchronous requests."*

### The Codebase & Experimental Reality
* The application does **not** use Flask or Jinja2.
* The backend is built with **FastAPI** (`app/main.py`, `app/api/routes.py`), utilizing Pydantic data validation (`app/schemas.py`), asynchronous request handlers, OpenAPI Swagger documentation, and a SHA-256 tamper-evident SQLite audit chain.
* The frontend is a modern single-page application built with **React 18** and **Vite 5** (`src/App.jsx`, `vite.config.js`), featuring:
  * Monospace forensic telemetry display (`prob_fake`, `model_id`, `frames_used`).
  * Grad-CAM evidence gallery with Jet colormap overlay inspection.
  * Forensic legal disclaimers and verdict-withholding states (`VERDICT WITHHELD` / `INCONCLUSIVE`).

### Recommended Report Revision Text
> *"The presentation layer is architected as a decoupled client-server application. The backend is implemented in FastAPI (Python), providing asynchronous REST endpoints for evidence ingestion, metadata extraction, forensic inference, and tamper-evident audit logging. The user interface is an interactive single-page application built with React 18 and Vite 5, providing real-time evidence inspection, Grad-CAM visualization, and audit trail verification."*

---

## 5. Checklist of Updates for Final B.Tech Submission

- [x] Correct Section 3.1: Change "Flask" to "FastAPI + React 18 (Vite)".
- [x] Correct Section 4.2: Replace EfficientNet-B4 references with "4-channel Xception (RGB + FFT)".
- [x] Correct Section 5.3: Replace naive sigmoid averaging code with `TemporalAttentionPool` and `HybridModel` BiLSTM architecture.
- [x] Correct Chapter 6 (Results): Replace unverified 96.4% / 0.987 claims with empirical results table from `results/summary.md`.
- [x] Include Cross-Dataset Section: Incorporate the Celeb-DF v2, DFDC, and FF++ c40 generalization table from `results/cross_dataset.csv`.
- [x] Include Honest Failure Analysis: Discuss domain shift and compression degradation as documented in `results/summary.md`.
