# CAPA-Fi — Architecture, Workflow & Methodology

> **CAPA-Fi** (**C**ategory-**A**ware **P**artial **A**daptation **Fi**ltering) is a source-free test-time domain adaptation system for multi-user Wi-Fi Human Activity Recognition (HAR) using CSI (Channel State Information) signals from the WiMANS benchmark and external cross-dataset evaluations (`EHUNAM`, `CSI-BFI-HAR`).

---

## Table of Contents

1. [Research Problem](#1-research-problem)
2. [System Overview](#2-system-overview)
3. [Module Architecture](#3-module-architecture)
   - [Module 1 — Data Pipeline](#module-1--data-pipeline)
   - [Module 2 — Model Architecture](#module-2--model-architecture)
   - [Module 3 — Adaptation Engine](#module-3--adaptation-engine)
   - [Module 4 — Evaluation & Benchmarking](#module-4--evaluation--benchmarking)
4. [End-to-End Workflow Pipeline](#4-end-to-end-workflow-pipeline)
5. [Tensor Contracts (Data Flow)](#5-tensor-contracts-data-flow)
6. [Training Objectives](#6-training-objectives)
7. [CAPA-Fi Novel Contributions](#7-capa-fi-novel-contributions)
8. [Configuration Reference](#8-configuration-reference)
9. [Directory Layout](#9-directory-layout)
10. [Checkpoint-Based Execution Pipeline](#10-checkpoint-based-execution-pipeline)

---

## 1. Research Problem

### Domain Shift in Wi-Fi HAR

Deploying HAR models trained in one environment (source domain — e.g., `classroom`, 5 GHz) to a different environment (target domain — e.g., `meeting_room`, 2.4 GHz) degrades performance due to:

- **Frequency band differences**: 2.4 GHz vs. 5 GHz multipath propagation profiles are structurally distinct
- **Environmental geometry**: Different room layouts alter CSI propagation paths and reflections
- **Partial label shift**: Target domain may have fewer activity classes than source (`Y_t ⊂ Y_s`)
- **Multi-user concurrency**: Up to `M=6` users producing superimposed reflections simultaneously

### Partial-Set Adaptation

In **partial domain adaptation**, the target label space `Y_t ⊆ Y_s`:

| Protocol | Source Classes | Target Classes |
|---|---|---|
| `closed_set` | `{1, 2, 3, 4, 5, 6}` | `{1, 2, 3, 4, 5, 6}` |
| `partial_75` | `{1, 2, 3, 4, 5, 6}` | `{1, 2, 3, 4}` — Wave & Pick-up absent |
| `partial_50` | `{1, 2, 3, 4, 5, 6}` | `{1, 2, 3}` — Fall, Wave & Pick-up absent |

Standard source-free entropy/diversity methods suffer **negative transfer** under partial-set conditions — absent source classes corrupt the diversity loss, forcing the model to spread predictions across classes that do not exist in the target environment. CAPA-Fi explicitly suppresses this via a learned category mask `γ_k`.

### Multi-User Complexity

A single CSI snapshot may contain **up to `M=6` concurrent users**, each performing a different activity. The model outputs a **set** of predictions — not a single label — which requires:
- **Permutation-invariant training**: Hungarian matching before cross-entropy
- **Multi-slot output head**: `M=6` parallel predictions over `K+1=7` classes
- **Occupancy gating**: Distinguishing empty rooms from occupied ones

---

## 2. System Overview

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                            CAPA-Fi Pipeline                             │
│                                                                         │
│  ┌──────────────┐    ┌──────────────────────┐    ┌───────────────────┐  │
│  │  MODULE 1    │    │      MODULE 2        │    │     MODULE 3      │  │
│  │  Data Engine │───▶│  Model Architecture  │───▶│ Adaptation Engine │  │
│  │  (Abey J.P.) │    │  (Ashlin Joe)        │    │ (Athishta P.A.)   │  │
│  └──────────────┘    └──────────────────────┘    └────────┬──────────┘  │
│                                                           │             │
│  WiMANS / Ext .npy ─▶ [B,3,3000,30] ─▶ HARModel ─▶ Adapted HARModel     │
│                                                           │             │
│                                         ┌─────────────────▼───────────┐ │
│                                         │       MODULE 4              │ │
│                                         │    Evaluation & Benchmark   │ │
│                                         │    (Fathima Bushara M.C.)   │ │
│                                         └─────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Module Architecture

### Module 1 — Data Pipeline

**Files**: `src/dataset.py`, `src/dataset_external.py`, `src/esp32_live_demo.py`  
**Utilities**: `src/utils/download_data.py`, `src/utils/augmentation.py`

Loads WiMANS `.npy` CSI files directly from WiMANS's native `annotation.csv` using domain filtering (`build_wimans_source_df`, `build_wimans_target_df`), unmapped-activity filtering (`filter_mapped_activities`), and session-grouped splitting (`split_by_session`) — with zero external `splits/*.csv` dependencies.

#### 1a. Data Download (`src/utils/download_data.py`)

```text
download_wimans_dataset()
    ├─ Check if .npy files already present in data/raw/WiMANS/
    ├─ kagglehub.dataset_download("shuokanghuang/wimans")  [with auto-resume, max 50 retries]
    ├─ Recursively discover .npy files in downloaded directory
    ├─ NTFS hard-link to data/raw/WiMANS/ (0 extra disk space on Windows)
    ├─ Auto-link/copy native annotation.csv to data/raw/WiMANS/annotation.csv
    └─ Optional: cleanup ~/.cache/kagglehub/ archive (~50 GB reclaimed)
```

#### 1b. WiMANS Dataset Preprocessing (`MultiUserCSIDatasetWithPreprocessing`)

```text
WiMANS annotation.csv
    ├─ build_wimans_domain_df(environment, wifi_band)
    ├─ filter_mapped_activities()  ──► Drops rows containing 'jump' or 'rotation'
    └─ split_by_session()          ──► Deterministic session-grouped split (0 overlap)

Raw .npy  [Time, Tx, Rx, S=30]
    ├─ Step 1: Reshape [T, Tx, Rx, 30] → [Tx*Rx, T, 30] and take first C = 3 channels
    ├─ Step 2: Z-score normalize over valid unpadded frames [0:min(T, 3000)] per channel
    └─ Step 3: Zero-pad or truncate Time axis → [C=3, T=3000, S=30], cache float16 if enabled

Output: x [3, 3000, 30] (float32),  target_slots [6] (torch.long)
```

If no `.npy` files exist and `strict=False` (default), a deterministic per-index synthetic tensor is returned. If `strict=True`, `FileNotFoundError` is raised.

#### 1c. External Generalization Datasets (`src/dataset_external.py`)

`ExternalCSIDataset` (`from_ehunam`, `from_csi_bfi_har`) standardizes 2D/3D/4D `EHUNAM` (single-user and `walk+sit` multi-user folders) and `CSI-BFI-HAR` `.npy` arrays to `[3, 3000, 30]` via vectorized bilinear interpolation (`F.interpolate`) and per-channel Z-score normalization, leaving WiMANS `src/dataset.py` strictly isolated.

#### 1d. Activity-to-Class Mapping & Multi-Slot Encoding (`extract_target_slots`)

| Class | Activity | Aliases |
|---|---|---|
| 0 | `NO_PERSON` | `no_person`, `none`, `nothing` |
| 1 | `Walk` | `walk`, `walking` |
| 2 | `Sit` | `sit`, `sit_down`, `sitting` |
| 3 | `Stand` | `stand`, `stand_up`, `standing` |
| 4 | `Fall` | `fall`, `lie_down`, `falling` |
| 5 | `Wave` | `wave`, `waving` |
| 6 | `Pick-up` | `pick_up`, `pickup`, `picking_up` |

```text
0 users: target_slots = [0, 0, 0, 0, 0, 0]
1 user (Walk):           [1, 0, 0, 0, 0, 0]
2 users (Walk, Sit):     [1, 2, 0, 0, 0, 0]
```

#### 1e. CSI Augmentation (`CSIAugmentor`)

All augmentations preserve `[B, C, T, S]`: `jitter` (`σ=0.05`), `scaling` (`σ=0.1`), `magnitude_warp` (`σ=0.2`, `knots=4`) enabled by default (`augment_prob=0.8`); `slice_shuffle` and `window_warp` optional. Frequency inversion (`torch.flip(x, dims=[-1])`) is created inline during training and adaptation.

---

### Module 2 — Model Architecture

**Files**: `src/models/backbone.py`, `src/models/classifier.py`, `src/models/rotation_head.py`, `src/models/har_model.py`, `src/models/matcher.py`, `src/models/losses.py`, `src/models/train_source.py`

#### 2a. Backbone: `SpatialTemporalBackbone` (`src/models/backbone.py`)

Encodes a CSI sample into a fixed-size latent vector `z ∈ ℝ^256`:

```text
Input: [B, C=3, T=3000, S=30]
  │
  ├─ CNN Block 1: Conv2D(3→32,  k=3, pad=1) + BN + ReLU + MaxPool2D(2,2) → [B, 32,  1500, 15]
  ├─ CNN Block 2: Conv2D(32→64, k=3, pad=1) + BN + ReLU + MaxPool2D(2,2) → [B, 64,   750,  7]
  ├─ CNN Block 3: Conv2D(64→128,k=3, pad=1) + BN + ReLU + MaxPool2D(2,2) → [B, 128,  375,  3]
  │
  ├─ Reshape: [B, 128, 375, 3] → permute → [B, 375, 128*3=384]  (dynamic: final_cnn_channels * (S // 8))
  ├─ BiLSTM(input=lstm_input_size, hidden=128, layers=2, bidirectional=True, dropout=0.2) → [B, 375, 256]
  ├─ Pool: [lstm_out.mean(dim=1), lstm_out.amax(dim=1)] → [B, 512]
  └─ Temporal Projection: Linear(512, 256) + LayerNorm(256) + GELU → z: [B, 256]
```

Using `[mean_pool, max_pool]` + `Linear + LayerNorm + GELU` preserves transient motions (`Fall`, `Pick-up`) alongside sustained states without changing the `[B, 256]` output contract.

#### 2b. Classifier: `MultiSlotLinear` (`src/models/classifier.py`)

```text
z [B, 256] → Linear(256, M*(K+1) = 42) → reshape → logits [B, M=6, K+1=7]
```

**Frozen during adaptation** (`requires_grad = False`). Returns raw pre-softmax logits.

#### 2c. Rotation Head: `BinaryRotationMLP` (`src/models/rotation_head.py`)

```text
z [B, 256] → Linear(256, 64) → ReLU → Linear(64, 2) → rot_logits [B, 2]
```

**Trainable during both source training and adaptation.** Labels: `0` = original, `1` = subcarrier-inverted (`dims=[-1]`).

#### 2d. Vectorized Hungarian Matcher (`src/models/matcher.py`)

Builds `[B, M, M]` cost matrices in vectorized PyTorch under `@torch.no_grad()` using `F.log_softmax(logits.detach().float(), dim=-1)` and advanced indexing (`-log_probs[batch_idx, slot_idx, target_idx]`), then solves `scipy.optimize.linear_sum_assignment` per sample. Zero gradients flow through this module.

#### 2e. Unified Model: `HARModel` (`src/models/har_model.py`)

Wires `backbone` + `classifier` + `rotation_head` with aliases `slot_head ≡ classifier` and `rot_head ≡ rotation_head`, `freeze_classifier()`, `unfreeze_backbone()`, `from_config(config)`, `save_checkpoint()`, and `load_checkpoint()`.

#### 2f. Vectorized Source Losses (`src/models/losses.py`)

- **`MatchedCrossEntropyLoss`**: Gathers matched logits `[B, M, K+1]` and targets `[B, M]` via vectorized indexing and runs a single `F.cross_entropy(..., weight=class_weights)` call. Default `no_person_weight=0.25` (normalized across all `7` classes) prevents Class `0` empty-slot collapse.
- **`SourceTrainingLoss`**: `L_source = L_matched_CE + λ_rot_source × F.cross_entropy(rot_logits, rot_labels)`.

#### 2g. Source Training (`src/models/train_source.py`)

```text
1. Build source_df via build_wimans_source_df(env="classroom", band="5GHz") → split_by_session(val_ratio=0.15)
2. Per batch (CUDA AMP autocast + GradScaler when on GPU):
   - x_aug = CSIAugmentor()(x)
   - x_combined, rot_labels, B = create_rotation_pair(x_aug)  [subcarrier flip dims=[-1]]
   - z_combined = model.backbone(x_combined)                  [2B, 256]
   - logits = model.classifier(z_combined[:B])                [B, 6, 7] (skips rotated half)
   - rot_logits = model.forward_rotation(z_combined)          [2B, 2]
   - losses = SourceTrainingLoss(logits, target_slots, rot_logits, rot_labels)
   - scaler.scale(losses["total"]).backward() → unscale_ → clip_grad_norm_(1.0) → scaler.step → scaler.update
3. Validate with validate_one_epoch() and compute composite score:
   val_score = 0.6 * ActiveAcc + 0.4 * SlotAcc - 0.1 * OccMAE
4. Save weights-only checkpoints/source_model.pt when val_score improves (after Epoch 2 warmup)
   and save full resumable checkpoints/source_resume.pt every epoch (--resume supported).
```

Dual-LR `AdamW`: `base_params` at `1e-3`, `rotation_head` at `2e-3` (`2×` backbone rate), `lambda_rot_source = 0.15`.

---

### Module 3 — Adaptation Engine

**Files**: `src/adaptation/confidence_masking.py`, `src/adaptation/loss_engine.py`, `src/adaptation/trainer.py`, `src/adaptation/run_adaptation.py`

#### 3a. Confidence Masking (`src/adaptation/confidence_masking.py`)

- **`compute_probs(logits)`**: Clamped softmax `[B, M, K+1]`.
- **`compute_sample_confidence(probs)`**: Active-slot-aligned normalized certainty over classes `1..K`, weighted by slot occupancy probability `p_act = probs[:, :, 1:].sum(dim=-1)` so multi-user samples are not penalized relative to empty-room samples.
- **`compute_occupancy(probs)`**: `p_occ = 1 - mean_m(probs[:, m, 0])`.
- **`CategoryMaskEngine`**: EMA (`β=0.90`) over confident (`max_act_prob >= τ_conf=0.15`) predictions with cosine-annealed temperature (`0.04 → 0.015`) producing soft category gates `γ_k = sigmoid((μ_k - τ_thresh) / τ_temp)` (`γ_0 = 1.0`).

#### 3b. Loss Engine (`src/adaptation/loss_engine.py`)

1. **Category-Masked Conditional Entropy `L_ent`**: Masked & renormalized slot entropy over active categories weighted by `w_i`.
2. **Active-Category Marginal Diversity `L_div`**: Computed strictly over active activity classes `1..K` (excluding Class `0` `NO_PERSON`), with inverse-frequency weights clamped `≤ 2.0`, scaled by `p_occ.mean()`.
3. **Rotation SSL Loss `L_rot`**: Cross-entropy on `(rot_logits_0, rot_logits_180)`.

`L_adapt = λ_ent·L_ent + λ_div·L_div + λ_rot·L_rot` (defaults: `1.0`, `0.05`, `0.30`).

#### 3c. Adaptation Trainer (`src/adaptation/trainer.py`)

`TargetAdaptationTrainer` / `CAPAFiAdaptationEngine`:
- **Parameter & BatchNorm isolation**: Freezes `slot_head` (`requires_grad=False`) and forces all `nn.BatchNorm1d`/`nn.BatchNorm2d` layers into `.eval()` mode at the start of `adapt_epoch()` so target batch/occupancy shifts cannot corrupt source BatchNorm running statistics.
- **Zero-waste rotation pass**: Computes `logits, z = self.model(x_target)` on the original batch and calls `z_180 = self.model.backbone(x_target_180)` directly on the subcarrier-inverted view, skipping the redundant `classifier` forward pass on `x_target_180`.
- **CUDA AMP**: Runs forward + loss inside `torch.amp.autocast("cuda", enabled=self.use_amp)` with `GradScaler`, casting logits to `float32` for probability/mask computation.

#### 3d. Adaptation Runner (`src/adaptation/run_adaptation.py`)

Builds the WiMANS target domain (`build_wimans_target_df`, `env="meeting_room"`, `band="2.4GHz"`), splits by session (`70%` `target_adapt`, `30%` held-out `target_test`, `session_overlap=0`), loads `checkpoints/source_model.pt` into `HARModel`, adapts via `CAPAFiAdaptationEngine`, asserts `verify_classifier_frozen()`, and saves `checkpoints/adapted_model.pt` + `results/adaptation_history.json`.

---

### Module 4 — Evaluation & Benchmarking

**Files**: `src/evaluation/metrics.py`, `src/evaluation/benchmark.py`

#### 4a. Evaluation Metrics (`src/evaluation/metrics.py`)

After Hungarian bipartite alignment (`match_slots_hungarian`), `evaluate_predictions()` computes:
- `slot_wise_accuracy` (`compute_slot_wise_accuracy(..., ignore_empty=False)`)
- `active_slot_accuracy` (`compute_slot_wise_accuracy(..., ignore_empty=True)`)
- `occupancy_mae` (`compute_occupancy_mae`)
- `macro_f1` & `macro_f1_active` (`compute_macro_f1`)
- `per_class_f1` (`compute_per_class_f1` for `Walk`, `Sit`, `Stand`, `Fall`, `Wave`, `Pick-up`)
- `exact_match_ratio` (`compute_exact_match_ratio`)

`evaluate_dataloader(model, dataloader, device="cpu")` evaluates any `(x, target_slots)` DataLoader (WiMANS, `EHUNAM`, or `CSI-BFI-HAR`).

#### 4b. Benchmarking & Publication Exports (`src/evaluation/benchmark.py`)

Evaluates real `source_model` and `adapted_model` checkpoints on the held-out 30% `target_test` split (never seen during adaptation) and optional external datasets (`--ehunam-dir`, `--csibfi-dir` via `ExternalCSIDataset`), printing and exporting three standardized tables with **zero fabricated or offset-derived fallback numbers** (missing checkpoints or datasets display `--`):

1. **Table 1 (`results/table_1_wimans.tex`)** — WiMANS Standalone (`Source-only` vs. `CAPA-Fi` across `closed_set`, `partial_75`, `partial_50`).
2. **Table 2 (`results/table_2_mushotfi_comparison.tex`)** — Baseline Comparison vs. `MU-SHOT-Fi` (closed-set values supplied via `--mushotfi-slot-acc`, `--mushotfi-occ-mae`, `--mushotfi-macro-f1` or config, defaulting to `--`; `partial_75` and `partial_50` marked `N/A`).
3. **Table 3 (`results/table_3_external_datasets.tex`)** — Cross-Dataset Generalization (`WiMANS (Target)`, `EHUNAM`, `CSI-BFI-HAR`).
4. **LaTeX Variables (`results/benchmark_variables.tex`)** — `\newcommand` macros populated strictly from real evaluated values or `--` / `N/A`.

---

## 4. End-to-End Workflow Pipeline

```text
PHASE 0: DATA DOWNLOAD
python -m src.utils.download_data
    └── data/raw/WiMANS/*.npy + annotation.csv

PHASE 1: SOURCE TRAINING
build_wimans_source_df(env="classroom", band="5GHz") → split_by_session(val_ratio=0.15)
    └── python -m src.models.train_source --config configs/default_config.yaml
        ├── CUDA AMP + vectorized HungarianMatcher + MatchedCrossEntropyLoss(no_person_weight=0.25)
        ├── z_combined = model.backbone(x_combined); logits = model.classifier(z_combined[:B])
        └── Saves checkpoints/source_model.pt (best val_score) & checkpoints/source_resume.pt

PHASE 2: TARGET ADAPTATION
build_wimans_target_df(env="meeting_room", band="2.4GHz") → split_by_session(val_ratio=0.30) [70% target_adapt]
    └── python -m src.adaptation.run_adaptation
        ├── Freezes slot_head + BatchNorm1d/2d eval() + CUDA AMP
        ├── z_180 = model.backbone(x_target_180)
        ├── Verify classifier bitwise frozen
        └── Saves checkpoints/adapted_model.pt & results/adaptation_history.json

PHASE 3: EVALUATION & BENCHMARKING
Held-out 30% target_test + optional EHUNAM / CSI-BFI-HAR
    └── python -m src.evaluation.benchmark --all-protocols --export-latex
        └── Saves results/benchmark_{protocol}.json, .png, table_1..3.tex, benchmark_variables.tex
```

---

## 5. Tensor Contracts (Data Flow)

| Tensor | Shape | Description |
|---|---|---|
| `x` | `[B, 3, 3000, 30]` | CSI input: channels × time × subcarriers |
| `x_combined` | `[2B, 3, 3000, 30]` | Rotation pair: original + freq-inverted |
| `z` | `[B, 256]` | Backbone latent embedding |
| `logits` | `[B, 6, 7]` | Multi-slot class logits (raw, pre-softmax) |
| `probs` | `[B, 6, 7]` | Softmax probabilities, clamped `[1e-7, 1-1e-7]` |
| `target_slots` | `[B, 6]` | Ground-truth class indices `∈ {0..6}` |
| `rot_logits` | `[2B, 2]` | Binary rotation logits (original + inverted) |
| `rot_labels` | `[2B]` | `0`=original, `1`=freq-inverted |
| `w_i` | `[B]` | Active-slot-aligned sample confidence weights `∈ [0, 1]` |
| `γ_k` | `[7]` | Category presence mask `∈ [0, 1]`, `γ_0=1.0` |
| `p_occ` | `[B]` | Room occupancy factor `∈ [0, 1]` |
| `μ_k` | `[7]` | EMA running class presence statistics |

---

## 6. Training Objectives

### Source Training

```text
L_source = L_matched_CE(logits [B,6,7], target_slots [B,6], Hungarian_assignments, class_weights)
         + λ_rot_source × CrossEntropy(rot_logits [2B,2], rot_labels [2B])
```

- `λ_rot_source = 0.15`, `no_person_weight = 0.25`
- Subcarrier-only inversion (`dims=[-1]`) breaks BiLSTM time-reversal symmetry

### Target Adaptation (CAPA-Fi)

```text
L_adapt = λ_ent · L_ent  +  λ_div · L_div  +  λ_rot · L_rot
```

- Default weights: `λ_ent = 1.0`, `λ_div = 0.05`, `λ_rot = 0.30`
- Trainable: `backbone` + `rotation_head`; Frozen: `classifier` (`slot_head`) + `BatchNorm1d/2d` stats

---

## 7. CAPA-Fi Novel Contributions

1. **Dynamic Category Presence Mask (`γ_k`)**: Continuous cosine-annealed sigmoid gate suppressing diversity pressure on absent source classes without hard-threshold extinction.
2. **Active-Class Occupancy-Gated Diversity (`p_occ`)**: Marginal diversity computed strictly over active classes `1..K` (clamped inverse-frequency `≤ 2.0`), scaled by `p̄_occ`.
3. **Active-Slot Sample Confidence Weighting (`w_i`)**: Weights sample entropy by occupancy-weighted conditional activity certainty across slots.
4. **BiLSTM-Safe Rotation SSL**: Subcarrier-axis inversion (`dims=[-1]`) avoids BiLSTM temporal symmetry collapse.
5. **Permutation-Invariant Multi-User Prediction**: Vectorized Hungarian matching across source training and evaluation.

---

## 8. Configuration Reference

| Section | Key | Value | Purpose |
|---|---|---|---|
| `system` | `seed` / `device` / `num_workers` | `42` / `cuda` / `4` | Reproducibility, device, workers |
| `data` | `window_size_T` / `subcarriers_S` / `channels_C` | `3000` / `30` / `3` | CSI tensor dimensions |
| `model` | `max_users_M` / `total_classes` / `latent_dim_D` | `6` / `7` / `256` | Multi-slot head & latent dims |
| `source_training` | `epochs` / `batch_size` | `50` / `32` | Source training schedule |
| `source_training` | `learning_rate` / `learning_rate_rot_head` | `1.0e-3` / `2.0e-3` | Dual-LR AdamW groups |
| `source_training` | `lambda_rot_source` / `no_person_weight` | `0.15` / `0.25` | SSL weight & Class 0 balance |
| `source_training` | `source_env` / `source_band` | `classroom` / `5GHz` | WiMANS source domain filter |
| `adaptation` | `method` / `target_env` / `target_band` | `capa_fi` / `meeting_room` / `2.4GHz` | Adaptation method & target domain |
| `adaptation` | `epochs` / `batch_size` / `learning_rate_backbone` | `30` / `32` / `5.0e-6` | Target adaptation schedule |
| `adaptation` | `lambda_ent` / `lambda_div` / `lambda_rot` | `1.0` / `0.05` / `0.30` | Adaptation loss weights |
| `adaptation` | `tau_conf` / `tau_thresh` / `tau_temp` / `ema_decay_beta` | `0.15` / `0.08` / `0.04` / `0.90` | Category mask parameters |

---

## 9. Directory Layout

```text
CAPA-Fi/
├── configs/default_config.yaml
├── checkpoints/
│   ├── source_model.pt
│   ├── source_resume.pt
│   └── adapted_model.pt
├── results/
│   ├── benchmark_{protocol}.json
│   ├── benchmark_{protocol}.png
│   ├── confusion_matrix_{protocol}.png
│   ├── table_1_wimans.tex
│   ├── table_2_mushotfi_comparison.tex
│   ├── table_3_external_datasets.tex
│   ├── benchmark_variables.tex
│   └── adaptation_history.json
├── data/
│   ├── README.md
│   └── raw/WiMANS/
├── docs/
│   ├── ARCHITECTURE.md
│   └── LEARNING_GUIDE.md
├── src/
│   ├── dataset.py
│   ├── dataset_external.py
│   ├── esp32_live_demo.py
│   ├── models/{backbone,classifier,rotation_head,har_model,matcher,losses,train_source}.py
│   ├── adaptation/{confidence_masking,loss_engine,trainer,run_adaptation,mock_inputs}.py
│   ├── evaluation/{metrics,benchmark}.py
│   └── utils/{augmentation,download_data}.py
├── tests/test_capa_fi.py
├── requirements.txt
└── README.md
```

---

## 10. Checkpoint-Based Execution Pipeline

| Phase | Command | Reads | Writes |
|---|---|---|---|
| Data Download | `python -m src.utils.download_data` | Kaggle API | `data/raw/WiMANS/*.npy`, `annotation.csv` |
| Source Training | `python -m src.models.train_source` | WiMANS `annotation.csv` + `.npy` | `checkpoints/source_model.pt`, `source_resume.pt` |
| Target Adaptation | `python -m src.adaptation.run_adaptation` | `source_model.pt` + target `annotation.csv` + `.npy` | `checkpoints/adapted_model.pt`, `results/adaptation_history.json` |
| Benchmark | `python -m src.evaluation.benchmark --all-protocols --export-latex` | `source_model.pt`, `adapted_model.pt`, held-out `target_test`, optional external dirs | `results/benchmark_{protocol}.json`, `.png`, `table_1..3.tex`, `benchmark_variables.tex` |
| ESP32 Live Demo | `python -m src.esp32_live_demo --source-pkl checkpoints/source_model.pkl` | `.pkl` source model + ESP32 capture/stream | `checkpoints/esp32_adapted_model.pt` + live UI |

### Loading Checkpoints Manually

```python
import torch
import yaml
from src.models.har_model import HARModel

with open("configs/default_config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

model = HARModel.from_config(config)
ckpt = model.load_checkpoint("checkpoints/source_model.pt")
model.freeze_classifier()
model.unfreeze_backbone()
```
