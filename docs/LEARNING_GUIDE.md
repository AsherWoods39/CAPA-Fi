# CAPA-Fi Learning Guide

A complete, beginner-friendly walkthrough of the **CAPA-Fi** codebase (`Context-Aware Partial-Set Source-Free Domain Adaptation for Multi-User Wi-Fi Human Activity Recognition`)—explaining every module, data shape, loss function, CLI flag, and execution step so it matches the refactored implementation exactly.

---

## Table of Contents

1. [What Problem Does CAPA-Fi Solve?](#1-what-problem-does-capa-fi-solve)
2. [End-to-End Architecture Overview](#2-end-to-end-architecture-overview)
3. [Module-by-Module Walkthrough](#3-module-by-module-walkthrough)
   - [3.1 Data Pipeline — `src/dataset.py`, `src/dataset_external.py`, `src/esp32_live_demo.py`](#31-data-pipeline--srcdatasetpy-srcdataset_externalpy-srcesp32_live_demopy)
   - [3.2 Configuration — `configs/default_config.yaml`](#32-configuration--configsdefault_configyaml)
   - [3.3 Spatial-Temporal Backbone — `src/models/backbone.py`](#33-spatial-temporal-backbone--srcmodelsbackbonepy)
   - [3.4 Classifier Head (`slot_head`) — `src/models/classifier.py`](#34-classifier-head-slot_head--srcmodelsclassifierpy)
   - [3.5 Rotation Auxiliary Head (`rot_head`) — `src/models/rotation_head.py`](#35-rotation-auxiliary-head-rot_head--srcmodelsrotation_headpy)
   - [3.6 Hungarian Bipartite Matcher — `src/models/matcher.py`](#36-hungarian-bipartite-matcher--srcmodelsmatcherpy)
   - [3.7 Source Training Losses — `src/models/losses.py`](#37-source-training-losses--srcmodelslossespy)
   - [3.8 Unified Model Container — `src/models/har_model.py`](#38-unified-model-container--srcmodelshar_modelpy)
   - [3.9 Source Domain Pre-Training — `src/models/train_source.py`](#39-source-domain-pre-training--srcmodelstrain_sourcepy)
   - [3.10 Confidence Masking & Sample Weighting — `src/adaptation/confidence_masking.py`](#310-confidence-masking--sample-weighting--srcadaptationconfidence_maskingpy)
   - [3.11 Adaptation Loss Engine — `src/adaptation/loss_engine.py`](#311-adaptation-loss-engine--srcadaptationloss_enginepy)
   - [3.12 Adaptation Trainer — `src/adaptation/trainer.py`](#312-adaptation-trainer--srcadaptationtrainerpy)
   - [3.13 Adaptation Entrypoint — `src/adaptation/run_adaptation.py`](#313-adaptation-entrypoint--srcadaptationrun_adaptationpy)
   - [3.14 Evaluation Metrics — `src/evaluation/metrics.py`](#314-evaluation-metrics--srcevaluationmetricspy)
   - [3.15 Benchmarking & LaTeX Export — `src/evaluation/benchmark.py`](#315-benchmarking--latex-export--srcevaluationbenchmarkpy)
4. [Order of Execution (Step-by-Step)](#4-order-of-execution-step-by-step)
5. [Mental Model: One Forward Pass](#5-mental-model-one-forward-pass)
6. [Common Questions & Design Rationale](#6-common-questions--design-rationale)
7. [Performance & Stability Fixes Applied](#7-performance--stability-fixes-applied)

---

## 1. What Problem Does CAPA-Fi Solve?

Wi-Fi Channel State Information (CSI) captures how radio waves bounce off human bodies in a room. When a model trained in a **Source Room** (e.g., WiMANS Classroom on 5 GHz) is deployed in a new **Target Room** (different furniture, walls, RF multipath, or even external hardware like ESP32, EHUNAM, or CSI-BFI-HAR), its accuracy drops sharply due to **domain shift**.

CAPA-Fi solves three simultaneous challenges without ever requiring labeled target data or access to raw source data during adaptation (**Source-Free Domain Adaptation**):

1. **Multi-User Occupancy & Activity Recognition:** Up to `M = 6` users may be present simultaneously in one clip. Each slot predicts either `0` (`NO_PERSON`) or one of `K = 6` activities (`Walk`, `Sit`, `Stand`, `Fall`, `Wave`, `Pick-up`), giving `K + 1 = 7` classes per slot.
2. **Permutation Invariance:** Slot order has no fixed meaning (`[Walk, Sit, 0, ...]` equals `[Sit, 0, Walk, ...]`), so source supervision uses **Hungarian bipartite matching** between the `M = 6` predicted slots and the `M = 6` target slots.
3. **Partial Category Shift:** The target environment may contain only a subset of the source activities (e.g., `Partial-75` or `Partial-50`). Standard uniform diversity losses force the model to hallucinate missing classes ("ghost users") and steal probability mass from empty `NO_PERSON` slots. CAPA-Fi fixes this using an **active-class-only** diversity loss (`1..K`), clamped inverse-frequency weighting, active-slot confidence weighting, and an auxiliary **subcarrier rotation** task.

---

## 2. End-to-End Architecture Overview

```text
[Phase 1: Source Pre-Training]
  WiMANS annotation.csv ─► build_wimans_source_df() ─► session split (85% train / 15% val)
  x [B, 3, 3000, 30] ──► SpatialTemporalBackbone ──► z [B, 256] ──► slot_head ──► logits [B, 6, 7]
                     └─► subcarrier flip x_rot ────► backbone  ──► rot_head  ──► rot_logits [2B, 2]
  Output: checkpoints/source_model.pt (best composite val_score) + checkpoints/source_resume.pt

[Phase 2: Source-Free Target Adaptation (Unlabeled)]
  WiMANS annotation.csv ─► build_wimans_target_df() ─► session split (70% target_adapt / 30% target_test)
  Freeze slot_head (requires_grad=False) & BatchNorm1d/2d (.eval())
  Train backbone + rot_head using: L_total = λ_ent * L_ent - λ_div * L_div + λ_rot * L_rot
  Output: checkpoints/adapted_model.pt + results/adaptation_history.json

[Phase 3: Evaluation & Benchmarking]
  Evaluate Source-only vs. CAPA-Fi on held-out 30% target_test (+ optional EHUNAM / CSI-BFI-HAR)
  Output: results/benchmark_<protocol>.json + results/table_{1,2,3}_*.tex + results/benchmark_variables.tex
```

---

## 3. Module-by-Module Walkthrough

### 3.1 Data Pipeline — `src/dataset.py`, `src/dataset_external.py`, `src/esp32_live_demo.py`

#### `src/dataset.py` (WiMANS Domain Builder & Preprocessor)
* **Vocabulary (`ACTIVITY_TO_CLASS`):**
  * `0`: `NO_PERSON`
  * `1`: `Walk`
  * `2`: `Sit`
  * `3`: `Stand`
  * `4`: `Fall`
  * `5`: `Wave`
  * `6`: `Pick-up`
* **Label Corruption Fix (`filter_mapped_activities`):** Raw WiMANS annotations also contain unmapped labels (`jump`, `rotation`). `filter_mapped_activities()` strips any row containing unmapped activities during dataset initialization so they are never silently coerced to class `0` (`NO_PERSON`).
* **Direct `annotation.csv` Loading (Zero `splits/*.csv` Dependency):**
  * `build_wimans_source_df(raw_data_dir, source_env="classroom", source_band="5GHz")` and `build_wimans_target_df(...)` read WiMANS's native `annotation.csv` directly and filter source vs. target domains dynamically.
* **Session-Grouped Splitting (`split_by_session`):**
  * Groups clips by session ID extracted via `_extract_session_id` (`row["label"].split("_")[1]`) before splitting (`85/15` for source train/val, `70/30` for target adapt/test). Clips from the same recording session never leak across splits.
* **Preprocessing & Caching (`MultiUserCSIDatasetWithPreprocessing`):**
  * Converts raw CSI arrays into standardized `FloatTensor [3, 3000, 30]` and left-packed `LongTensor [6]` target slots.
  * Applies per-channel Z-score normalization across `(T, S)` (`[3000, 30]`).
  * Caches preprocessed `float16` tensors in RAM and/or disk (`/tmp/capa_fi_cache` on Kaggle) so subsequent epochs skip `.npy` disk parsing.

#### `src/dataset_external.py` (`ExternalCSIDataset`)
* Evaluates cross-dataset generalization without touching `src/dataset.py` or requiring `annotation.csv`.
* Provides `ExternalCSIDataset.from_ehunam(...)` and `ExternalCSIDataset.from_csi_bfi_har(...)`.
* `_align_to_wimans_contract()` accepts arbitrary `2D/3D/4D` CSI or BFI arrays (`[T, S]`, `[C, T, S]`, `[T, Tx, Rx, S]`), aligns channels to `3`, resamples `(T, S) -> (3000, 30)` via `F.interpolate(..., mode="bilinear", align_corners=False)`, and applies per-channel Z-score normalization.

#### `src/esp32_live_demo.py` (Standalone Live ESP32 Pipeline)
* Keeps ESP32 packet ingestion and preprocessing (`ESP32CSIPreprocessor`, `ESP32StreamReader`) completely separate from `src/dataset.py`.
* Supports exporting/loading a portable `.pkl` source artifact (`--export-pkl`, `--from-pt`, `--source-pkl`), running live target adaptation via `CAPAFiAdaptationEngine` (`src/adaptation/trainer.py`), and streaming predictions from `--source {simulate,file,udp,serial}` (`--num-rx`, `--udp-port`, `--serial-port`, `--input-path`, `--epochs`, `--no-ui`).

---

### 3.2 Configuration — `configs/default_config.yaml`

Centralizes model dimensions, data paths, source training hyperparameters, adaptation weights, and evaluation settings so no script hardcodes divergent defaults.

Key active settings:
* **Data / Model:** `in_channels: 3`, `time_steps: 3000`, `subcarriers: 30`, `num_slots: 6`, `num_activity_classes: 6`, `feature_dim: 256`.
* **Source Training:** `learning_rate_rot_head: 2.0e-3`, `lambda_rot_source: 0.15`, `no_person_weight: 0.25`.
* **Target Adaptation:** `learning_rate_backbone: 5.0e-6`, `lambda_ent: 1.0`, `lambda_div: 0.05`, `lambda_rot: 0.30`, `tau_thresh: 0.08`.

---

### 3.3 Spatial-Temporal Backbone — `src/models/backbone.py`

* **Class:** `SpatialTemporalBackbone`
* **Spatial Encoder:** Three `CNN2DBlock` blocks (`3 -> 32 -> 64 -> 128`), each applying `Conv2d(k=3, p=1, bias=False) -> BatchNorm2d -> ReLU -> MaxPool2d(2, 2) -> Dropout2d(0.2)`:
  * `[B, 3, 3000, 30]` -> `[B, 32, 1500, 15]` -> `[B, 64, 750, 7]` -> `[B, 128, 375, 3]`
* **Dynamic BiLSTM Input:** Reshapes `[B, 128, 375, 3]` into `[B, 375, C * S]`. `lstm_input_size` is computed dynamically from `final_cnn_channels * (subcarriers // 8)` (which equals `128 * 3 = 384` for `30` subcarriers) so config changes never break shape invariants.
* **Transient-Preserving Temporal Pooling:**
  * A 2-layer BiLSTM produces `[B, 375, 256]`.
  * Instead of pure `mean(dim=1)` (which dilutes brief actions like `Fall` or `Pick-up` across empty frames), the backbone concatenates `[lstm_out.mean(dim=1), lstm_out.amax(dim=1)]` -> `[B, 512]` and projects through `Linear(512, 256) -> LayerNorm -> GELU` to produce `z: [B, 256]`.

---

### 3.4 Classifier Head (`slot_head`) — `src/models/classifier.py`

* Maps `z: [B, 256]` to `logits: [B, 6, 7]` (`6` user slots, each predicting logits over `NO_PERSON` + `6` activities).
* Trained during Source Pre-Training and **strictly frozen** (`requires_grad=False`) during Target Adaptation to guarantee hypothesis-transfer stability.

---

### 3.5 Rotation Auxiliary Head (`rot_head`) — `src/models/rotation_head.py`

* Binary MLP classifier mapping `z: [2B, 256]` to `rot_logits: [2B, 2]` predicting whether a sample's subcarriers were flipped along the frequency axis (`dims=[-1]`, 0 deg vs. 180 deg).
* Provides self-supervised directional signal on unlabeled target CSI without risking activity label collapse.

---

### 3.6 Hungarian Bipartite Matcher — `src/models/matcher.py`

* **Class:** `HungarianMatcher`
* `compute_cost_matrix()` constructs the `[B, M, M]` negative log-probability cost matrix in **vectorized PyTorch** (`-log_probs[batch_idx, slot_idx, target_idx]`) over detached `.float()` logits before running `scipy.optimize.linear_sum_assignment` on CPU.
* Returns `(row_indices, col_indices)` giving the minimum-cost permutation pairing each predicted slot to a ground-truth slot.

---

### 3.7 Source Training Losses — `src/models/losses.py`

* **`MatchedCrossEntropyLoss`:**
  * Uses the `row_indices` and `col_indices` returned by `HungarianMatcher` to gather `matched_logits = logits[batch_idx, row_indices]` (`[B, M, K+1]`) and compute a **single vectorized** `F.cross_entropy(...)` call instead of `B * M` Python loop calls.
  * Supports `class_weights` with `no_person_weight: 0.25` (and weight `1.0` for active classes `1..6`) so ~80% empty `NO_PERSON` slots do not dominate gradients and stall active activity learning.
* **Rotation Loss Weight:** Combined source loss weights auxiliary rotation loss by `lambda_rot_source = 0.15`.

---

### 3.8 Unified Model Container — `src/models/har_model.py`

* **Class:** `HARModel` (`HARModel.from_config(cfg)`)
* Wraps `backbone`, `classifier` (exposed also as `self.slot_head`), and `rotation_head` (exposed also as `self.rot_head`).
* `forward(x)` returns `(logits [B, 6, 7], z [B, 256])`; `forward_rotation(z)` returns `rot_logits [*, 2]`.
* `save_checkpoint()` / `load_checkpoint()` store lightweight state dicts separately (`backbone`, `classifier`, `rotation_head`).

---

### 3.9 Source Domain Pre-Training — `src/models/train_source.py`

* **Dataset Construction:** Builds `source_df` directly via `build_wimans_source_df()`, filters unmapped activities, and splits `85% / 15%` with `split_by_session` (`0` session overlap).
* **Efficient Rotation Forward Pass:** `create_rotation_pair(x)` stacks original and frequency-flipped CSI into `[2B, 3, 3000, 30]`. Training computes `z_combined = model.backbone(x_combined)` once and runs `logits = model.classifier(z_combined[:B])` only on the unflipped half (skipping unnecessary classifier compute on the rotated half), while running `rot_head(z_combined)` on all `2B` embeddings.
* **Balanced Dual LR & AMP:** Uses `learning_rate_rot_head = 2.0e-3` (`2x` backbone LR) and `lambda_rot_source = 0.15` under `torch.amp.autocast('cuda')` + `GradScaler`.
* **Composite Validation Selection:** `validate_one_epoch()` measures `matched_ce`, `slot_wise_accuracy`, `active_slot_accuracy`, and `occupancy_mae`. After an initial 2-epoch warmup, `checkpoints/source_model.pt` is saved only when composite score improves:
  $$\text{Score}_{\text{val}} = 0.6 \times \text{ActiveAcc} + 0.4 \times \text{SlotAcc} - 0.1 \times \text{OccMAE}$$
* **Resumable Kaggle Training:** Saves `checkpoints/source_resume.pt` every epoch for `--resume`.
* **CLI Flags:** `--config`, `--epochs`, `--batch_size`, `--limit_batches`, `--log_interval`, `--resume`.

---

### 3.10 Confidence Masking & Sample Weighting — `src/adaptation/confidence_masking.py`

* **Class:** `CategoryMaskEngine` (`update_mask`, `compute_sample_confidence`, `update_and_compute`)
* **Partial-Shift Masking:** Uses threshold `tau_thresh = 0.08` to suppress classes absent in the target room so `L_div` does not force predictions onto nonexistent activities.
* **Active-Slot Confidence Weighting (`compute_sample_confidence`):** Computes `w_i` from active-slot certainty over classes `1..K` weighted by estimated occupancy, so multi-user clips are not unfairly downweighted compared to mostly empty clips.

---

### 3.11 Adaptation Loss Engine — `src/adaptation/loss_engine.py`

* **Class:** `CAPAFiLossEngine`
* Combines:
  1. `L_ent` (`lambda_ent = 1.0`): Confidence-weighted entropy minimization on target slot predictions.
  2. `L_div` (`lambda_div = 0.05`): **Excludes Class `0` (`NO_PERSON`)**, computing marginal diversity strictly over active classes `1..K` masked by `category_mask[1:]` with inverse-frequency weights clamped `<= 2.0`. This prevents the backbone from stealing empty-slot mass and hallucinating ghost users.
  3. `L_rot` (`lambda_rot = 0.30`): Self-supervised binary cross-entropy on `0 deg` vs. `180 deg` subcarrier flips.

---

### 3.12 Adaptation Trainer — `src/adaptation/trainer.py`

* **Class:** `TargetAdaptationTrainer` (and alias `CAPAFiAdaptationEngine`)
* **Frozen Classifier Verification:** Freezes `slot_head` (`requires_grad=False`) before adaptation and verifies bitwise invariance with `verify_classifier_frozen()`.
* **BatchNorm Stability:** Explicitly keeps all `nn.BatchNorm1d` and `nn.BatchNorm2d` layers in `.eval()` mode during `adapt_epoch()` so target batch sizes and occupancy shifts cannot corrupt source BatchNorm running statistics against the frozen classifier.
* **Optimized Rotation Pass:** Calls `z_180 = self.model.backbone(x_target_180)` directly on the frequency-flipped view instead of calling `self.model(x_target_180)` (skipping the unused classifier pass).
* **Mixed Precision:** Uses CUDA AMP (`torch.amp.autocast('cuda')` + `GradScaler`) when running on GPU.

---

### 3.13 Adaptation Entrypoint — `src/adaptation/run_adaptation.py`

* Loads target domain data directly from WiMANS `annotation.csv` via `build_wimans_target_df()`, applies `filter_mapped_activities()`, and splits by session (`split_by_session(df, val_ratio=0.30, seed=42)`): **70% `target_adapt`** (unlabeled adaptation) vs. **30% `target_test`** (held-out evaluation).
* Loads `HARModel` from `checkpoints/source_model.pt` (never uses a synthetic `MockHARModel` fallback in production).
* Adapts `backbone` + `rot_head` (`learning_rate_backbone = 5.0e-6`) and saves `checkpoints/adapted_model.pt` + `results/adaptation_history.json`.
* **CLI Flags:** `--config`, `--epochs`, `--batch_size`, `--limit_batches`, `--checkpoint`.

---

### 3.14 Evaluation Metrics — `src/evaluation/metrics.py`

Provides permutation-invariant multi-user metrics used across validation and benchmarking:
* `slot_wise_accuracy`: Overall slot classification accuracy (`0..6`) after Hungarian matching.
* `active_slot_accuracy`: Accuracy restricted to non-empty ground-truth slots (`1..6`), preventing empty slots from masking activity confusion.
* `occupancy_mae`: Mean absolute error between predicted active user count and true user count.
* `macro_f1`: Unweighted mean F1 across classes.
* `macro_f1_active`: Unweighted mean F1 strictly across active activity classes `1..6`.
* `per_class_f1` (`compute_per_class_f1`): Per-class F1 breakdown across `Walk`, `Sit`, `Stand`, `Fall`, `Wave`, `Pick-up`.
* `exact_match_ratio`: Fraction of samples where all `M = 6` Hungarian-matched slots are correct.
* `evaluate_dataloader(...)`: Batched helper computing all metrics cleanly from a model and PyTorch `DataLoader`.

---

### 3.15 Benchmarking & LaTeX Export — `src/evaluation/benchmark.py`

* **Zero Fabricated Results:** `benchmark.py` evaluates real checkpoints (`checkpoints/source_model.pt` and `checkpoints/adapted_model.pt`) on the held-out `30% target_test` split (`prepare_evaluation_data()`, `evaluate_model_on_data()`). If a checkpoint or external dataset is missing, cells record `None` and display `--` rather than substituting synthetic or literature-offset fallbacks.
* **Generated Files:**
  * `results/benchmark_<protocol>.json` (structured evaluation metrics)
  * `results/table_1_wimans.tex` — **Table 1: WiMANS Standalone** (`Source-only` vs. `CAPA-Fi` across `closed_set`, `partial_75`, `partial_50`)
  * `results/table_2_mushotfi_comparison.tex` — **Table 2: Baseline Comparison vs. `MU-SHOT-Fi`** (optional closed-set values from Radwan & Tabassum, IEEE IoTJ 2026 passed via `--mushotfi-slot-acc`, `--mushotfi-occ-mae`, `--mushotfi-macro-f1` or config; `partial_75` and `partial_50` marked `N/A`)
  * `results/table_3_external_datasets.tex` — **Table 3: Cross-Dataset Generalization** (`WiMANS (Target)`, `EHUNAM`, `CSI-BFI-HAR` via `--ehunam-dir` and `--csibfi-dir` using `ExternalCSIDataset`)
  * `results/benchmark_variables.tex` — LaTeX `\newcommand` macros containing only real evaluated values or `--` / `N/A`
* **Visualizations:** Also preserves `plot_confusion_matrix`, `plot_tsne_embeddings`, `plot_loss_curves`, `plot_benchmark_summary`, and `compute_absent_class_mass`.
* **CLI Flags:** `--config`, `--protocol`, `--all-protocols`, `--checkpoint`, `--source-checkpoint`, `--samples`, `--mushotfi-slot-acc`, `--mushotfi-occ-mae`, `--mushotfi-macro-f1`, `--ehunam-dir`, `--csibfi-dir`, `--export-latex`.

---

## 4. Order of Execution (Step-by-Step)

```text
[1] pytest tests/test_capa_fi.py -v                 ──► Verify all 83 unit/contract tests pass
[2] python -m src.utils.download_data               ──► Download & preprocess WiMANS
[3] python -m src.models.train_source               ──► Produces checkpoints/source_model.pt
[4] python -m src.adaptation.run_adaptation         ──► Produces checkpoints/adapted_model.pt
[5] python -m src.evaluation.benchmark              ──► Produces results/benchmark_<protocol>.json & .tex tables
```

For real-time target-device deployment after Step 3:
```text
[ESP32 Live Demo] python -m src.esp32_live_demo --from-pt checkpoints/source_model.pt --export-pkl checkpoints/source_model.pkl --source simulate
```

---

## 5. Mental Model: One Forward Pass

### During Source Training (`src/models/train_source.py`)
```python
x_combined, rot_labels, B = create_rotation_pair(x)  # [2B, 3, 3000, 30]
z_combined = model.backbone(x_combined)              # [2B, 256]
logits = model.classifier(z_combined[:B])            # [B, 6, 7] (skip rotated half!)
rot_logits = model.rotation_head(z_combined)         # [2B, 2]
loss = L_matched_ce(logits, y) + 0.15 * CE(rot_logits, rot_labels)
```

### During Target Adaptation (`src/adaptation/trainer.py`)
```python
# slot_head is frozen (requires_grad=False); BatchNorm1d/2d layers are kept in .eval()
logits, z = model(x_target)                          # [B, 6, 7], [B, 256]
rot_logits = model.forward_rotation(z)               # [B, 2]
z_180 = model.backbone(x_target_180)                 # [B, 256] (skip redundant classifier pass!)
rot_logits_180 = model.forward_rotation(z_180)       # [B, 2]
# Compute L_ent + active-only L_div + L_rot and update ONLY backbone + rot_head
```

---

## 6. Common Questions & Design Rationale

**Q: Where is `MockHARModel` used?**
Only inside unit tests ([tests/test_capa_fi.py](file:///c:/Users/sindh/source/repos/AsherWood39/CAPA-Fi/tests/test_capa_fi.py)) to test tensor contracts quickly without loading full checkpoints. Production adaptation (`src/adaptation/run_adaptation.py`) and evaluation (`src/evaluation/benchmark.py`) always instantiate `HARModel`.

**Q: Why do we have two learning rates in `train_source.py` (`learning_rate_rot_head = 2e-3` vs backbone `1e-3`)?**
Early experiments with `10x` LR (`1e-2`) caused `rot_head` to saturate too quickly and pull backbone features toward trivial subcarrier-flip memorization. Keeping `rot_head` at `2x` (`2e-3`) with `lambda_rot_source = 0.15` balances activity classification and spatial orientation awareness.

**Q: Why did validation `matched_ce` stop improving after Epoch 1 in naive training?**
Because ~80% of WiMANS slots are empty (`NO_PERSON`). With unweighted CE, predicting `NO_PERSON` everywhere lowers average CE to `~0.68` while yielding ~10% `active_slot_accuracy`. Using `no_person_weight = 0.25` and selecting checkpoints with composite `val_score = 0.6*ActiveAcc + 0.4*SlotAcc - 0.1*OccMAE` picks the checkpoint that actually recognizes human activities.

---

## 7. Performance & Stability Fixes Applied

| Issue Found | Root Cause | Fix Implemented |
| :--- | :--- | :--- |
| Unmapped labels mapped to `NO_PERSON` | `jump` / `rotation` not in `ACTIVITY_TO_CLASS` | Filtered during `__init__` via `filter_mapped_activities()` |
| Session leakage across splits | Random clip-level splits | Session-grouped `split_by_session()` (`0` overlap) |
| Dependence on static `splits/*.csv` | Hardcoded split CSV loaders | Direct domain builders reading WiMANS `annotation.csv` |
| Slow Hungarian matching & CE loss | Python loops over `B x M x M` and `B x M` | Vectorized PyTorch cost matrix & `F.cross_entropy` gather |
| Ghost user hallucination in adaptation | Class `0` included in `L_div` + unbounded inverse freq | Excluded Class `0` from `L_div`; clamped `w_k <= 2.0`; aligned `w_i` with active slots |
| Corrupted BatchNorm stats in adaptation | BatchNorm layers updated running stats under `train()` | Locked `nn.BatchNorm1d`/`nn.BatchNorm2d` to `.eval()` inside `adapt_epoch()` |
| Wasted classifier compute on rotated CSI | `model(x_combined)` / `model(x_target_180)` ran classifier on rotated views | Direct `model.backbone(...)` calls skipping unused classifier logits |
| Missing `target_test` / `splits` separation & fabricated numbers | Outdated synthetic/offset benchmark fallbacks | Real checkpoint evaluation + `--` / `N/A` placeholders in 3 clean `.tex` tables |
