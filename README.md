# CAPA-Fi: Category-Aware Partial Adaptation Filtering for Wi-Fi Sensing

> **Source-Free, Partial-Set, Multi-User Human Activity Recognition via CSI**

---

## Abstract

**CAPA-Fi** (Category-Aware Partial Adaptation Filtering) is a source-free unsupervised domain adaptation framework for multi-user Wi-Fi Human Activity Recognition (HAR) using Channel State Information (CSI). It addresses a practical and underexplored challenge: deploying a HAR model trained in one physical environment to a different environment where (a) no labeled target data is available, and (b) the target environment contains only a *subset* of the activity categories seen during training.

Standard source-free entropy/diversity adaptation methods suffer from **negative transfer** under this *partial-set* regime — their diversity losses inadvertently spread predictions across activity categories that are physically absent in the target environment. CAPA-Fi eliminates this failure mode via a novel **Dynamic Category Presence Mask γ_k**, an EMA-tracked, sigmoid-gated per-class confidence signal that continuously suppresses negative transfer from absent source categories.

The system models up to **M = 6 simultaneous users**, each performing a distinct activity, using a **permutation-invariant slot-based architecture**. Predictions are resolved via Hungarian Bipartite Matching at both train-time (source) and eval-time, making the model fully invariant to user ordering. A **subcarrier-axis frequency-inversion SSL auxiliary task** (BiLSTM-safe rotation pretext) provides a label-free geometric consistency signal throughout adaptation.

CAPA-Fi is evaluated on the [WiMANS](https://www.kaggle.com/datasets/shuokanghuang/wimans) dataset across three domain-shift protocols (`closed_set`, `partial_75`, `partial_50`), compared against published `MU-SHOT-Fi` closed-set numbers when provided, and tested for cross-dataset generalization on external datasets (`EHUNAM`, `CSI-BFI-HAR`).

---

## Introduction

### The Problem: Multi-User Wi-Fi HAR Under Partial Domain Shift

Wi-Fi Channel State Information (CSI) signals encode how a physical environment scatters electromagnetic waves. As people move, their reflections imprint unique, activity-correlated patterns onto the CSI amplitude and phase. Deep learning models trained on these patterns achieve strong performance within a fixed environment, but **generalize poorly** across:

- **Frequency bands** — 5 GHz vs. 2.4 GHz multipath profiles differ structurally
- **Room geometries** — reflections depend on furniture, wall materials, and layout
- **Antenna configurations** — different Tx×Rx pairs produce different channel matrices

The **domain shift** problem is compounded for multi-user scenarios: up to 6 people may be present simultaneously, and their superimposed CSI reflections form a highly complex mixture signal. The model must output a *set* of predictions — not a single label — and must do so without knowing how many people are present or what order they appear in.

A further real-world complication is **partial-set label shift**: a corporate meeting room (source) might include Walk, Sit, Stand, Fall, Wave, and Pick-up activities; a residential living room (target) might contain only Walk, Sit, Stand, and Fall. Under naive SFUDA, the diversity loss would still penalize non-uniform predictions across Wave and Pick-up even though those classes are structurally absent — degrading both accuracy and confidence calibration.

### What CAPA-Fi Contributes

1. **Dynamic Category Presence Mask (`γ_k`)** — A soft, EMA-tracked sigmoid gate per activity class, updated from confident pseudo-predictions on unlabeled target batches. The mask suppresses diversity pressure on absent classes while preserving gradient flow for present ones. Temperature is cosine-annealed to sharpen gating as adaptation progresses.
2. **Occupancy-Gated Active Diversity (`p_occ`)** — Diversity is computed strictly over active classes `1..K` (excluding Class 0 `NO_PERSON`, with inverse-frequency weights clamped `≤ 2.0`) and scaled by estimated room occupancy `p_occ = 1 − p̄_NO_PERSON`, preventing ghost-user hallucinations and spurious diversity pressure in empty rooms.
3. **Active-Slot Sample Confidence Weighting (`w_i`)** — Occupancy-weighted conditional certainty over active classes `1..K` weights sample entropy without penalizing multi-user samples relative to empty-room samples.
4. **BiLSTM-Safe Rotation SSL** — A self-supervised auxiliary task based on *subcarrier-axis* frequency inversion (`torch.flip(x, dims=[-1])`). Temporal-axis flip is avoided because the BiLSTM + `[mean_pool, max_pool]` projection creates time-reversal symmetry that collapses rotation loss toward `ln(2) ≈ 0.693`.
5. **Permutation-Invariant Multi-Slot Architecture** — Hungarian Bipartite Matching at both source training and evaluation time, with a frozen multi-slot linear head (`g_θ`) and frozen `BatchNorm1d/2d` running stats during adaptation.

---

## Benchmark Metrics & Protocols

All metrics in [`src/evaluation/metrics.py`](src/evaluation/metrics.py) are computed on **Hungarian-matched** multi-slot predictions (`match_slots_hungarian`) before evaluation:

| Metric / Helper | Key / Function | Description |
|---|---|---|
| **Slot-Wise Accuracy** | `slot_wise_accuracy` | Accuracy across all `B × M` slots (including `NO_PERSON` empty slots). |
| **Active Slot Accuracy** | `active_slot_accuracy` | Accuracy restricted to occupied slots (`target != 0`). |
| **Occupancy MAE** | `occupancy_mae` | Mean Absolute Error `mean(|count(ŷ≠0) − count(y≠0)|)` in active user count (lower is better). |
| **Macro F1** | `macro_f1` | Unweighted macro F1 across all `7` classes (`0..6`). |
| **Active Macro F1** | `macro_f1_active` | Unweighted macro F1 across active activity classes `1..6` (`Walk..Pick-up`). |
| **Per-Class F1** | `per_class_f1` | Individual F1 dictionary for `Walk`, `Sit`, `Stand`, `Fall`, `Wave`, and `Pick-up` (`compute_per_class_f1`). |
| **Exact Match Ratio** | `exact_match_ratio` | Fraction of samples where all `M = 6` slots match exactly. |
| **DataLoader Evaluator** | `evaluate_dataloader(...)` | Evaluates any `(x, target_slots)` DataLoader (WiMANS, `EHUNAM`, or `CSI-BFI-HAR`) and returns the full metrics dict above. |

### Benchmark Protocol Definitions

| Protocol | Source Classes | Target Classes | Description |
|---|---|---|---|
| `closed_set` | `{1..6}` | `{1..6}` | No class shift — standard domain adaptation |
| `partial_75` | `{1..6}` | `{1, 2, 3, 4}` | `Wave` (5) and `Pick-up` (6) absent in target |
| `partial_50` | `{1..6}` | `{1, 2, 3}` | `Fall` (4), `Wave` (5), and `Pick-up` (6) absent |

### Benchmark Reporting Policy & Generated Tables

All reported metrics come **strictly from real evaluated checkpoints** (or `--` when a checkpoint or external dataset is missing — no synthetic or offset-fabricated numbers are ever substituted). For `MU-SHOT-Fi`, optional closed-set baseline numbers from Radwan & Tabassum (IEEE IoTJ, 2026) may be supplied explicitly via CLI flags (`--mushotfi-slot-acc`, `--mushotfi-occ-mae`, `--mushotfi-macro-f1`) or `configs/default_config.yaml` (`evaluation.mushotfi`).

When `--export-latex` is passed, [`src/evaluation/benchmark.py`](src/evaluation/benchmark.py) writes four `.tex` files to `results/`:
1. `results/table_1_wimans.tex` — **Table 1: WiMANS Standalone** (`Source-only` vs. `CAPA-Fi` across `closed_set`, `partial_75`, `partial_50`).
2. `results/table_2_mushotfi_comparison.tex` — **Table 2: Baseline Comparison vs. `MU-SHOT-Fi`** (closed-set values supplied via `--mushotfi-*` or config, defaulting to `--`; `partial_75` and `partial_50` marked `N/A`).
3. `results/table_3_external_datasets.tex` — **Table 3: Cross-Dataset Generalization** (`WiMANS (Target)`, `EHUNAM`, `CSI-BFI-HAR` loaded via `ExternalCSIDataset` when `--ehunam-dir` and `--csibfi-dir` are passed, otherwise `--`).
4. `results/benchmark_variables.tex` — LaTeX `\newcommand` macros populated strictly from real evaluated values or `--` / `N/A`.

---

## Activity Classes

| Class Index | Activity | WiMANS / Folder Aliases |
|---|---|---|
| 0 | `NO_PERSON` (empty slot) | `no_person`, `none`, `nothing` |
| 1 | `Walk` | `walk`, `walking` |
| 2 | `Sit` | `sit`, `sit_down`, `sitting` |
| 3 | `Stand` | `stand`, `stand_up`, `standing` |
| 4 | `Fall` | `fall`, `lie_down`, `falling` |
| 5 | `Wave` | `wave`, `waving` |
| 6 | `Pick-up` | `pick_up`, `pickup`, `picking_up` |

---

## Requirements

- Python `>= 3.9`
- `torch >= 2.0.0`, `torchvision >= 0.15.0`, `torchaudio >= 2.0.0`
- `numpy >= 1.23.0`, `scipy >= 1.10.0`, `PyWavelets >= 1.4.0`, `h5py >= 3.8.0`
- `scikit-learn >= 1.2.0`, `pyyaml >= 6.0`, `tqdm >= 4.65.0`, `tensorboard >= 2.12.0`
- `matplotlib >= 3.7.0`, `seaborn >= 0.12.0`, `pytest >= 7.3.0`, `kagglehub >= 0.2.0`

---

## Guide A: Dataset Experimentation Pipeline (WiMANS + External Datasets)

Follow this guide to train from scratch on WiMANS, adapt to the held-out target room, and evaluate across WiMANS, `EHUNAM`, and `CSI-BFI-HAR`.

### 1. Environment Setup & Pre-Flight Test

```bash
pip install -r requirements.txt
pytest tests/test_capa_fi.py -v
```

All 83 tests in [`tests/test_capa_fi.py`](tests/test_capa_fi.py) verify dataset contracts, backbone/head shapes, vectorized Hungarian matching, confidence masking, adaptation isolation, and benchmark exports.

### 2. Download WiMANS

> **Kaggle API key required** for automated download: place your credentials in `~/.kaggle/kaggle.json` first.

```bash
python -m src.utils.download_data
```

Useful options:

```bash
# Custom target directory and retry configuration:
python -m src.utils.download_data --target-dir data/raw/WiMANS --retries 50 --retry-delay 5.0

# Free ~50 GB of kagglehub cache archive after extraction:
python -m src.utils.download_data --cleanup-cache
```

- Populates `data/raw/WiMANS/*.npy` (using zero-copy NTFS hard links on Windows) and auto-links WiMANS's native `annotation.csv` so `build_wimans_source_df()` and `build_wimans_target_df()` work offline with zero external split CSVs.
- Rows containing unmapped WiMANS labels (`jump`, `rotation`) are automatically excluded by `filter_mapped_activities()`, and `split_by_session()` enforces zero session leakage between train/val and adapt/test splits.

### 3. Source Domain Pre-Training

Train `HARModel` (`backbone` + `classifier` + `rotation_head`) on the WiMANS source domain (`environment="classroom"`, `wifi_band="5GHz"`):

```bash
python -m src.models.train_source --config configs/default_config.yaml
```

Fast CPU smoke test / resume flags:

```bash
# Fast CPU smoke test:
python -m src.models.train_source --config configs/default_config.yaml \
    --epochs 2 --batch_size 4 --limit_batches 5

# Resume an interrupted Kaggle / local run from checkpoints/source_resume.pt:
python -m src.models.train_source --config configs/default_config.yaml --resume
```

**CLI flags (`src/models/train_source.py`):**

| Flag | Default | Description |
|---|---|---|
| `--config` | `configs/default_config.yaml` | Path to YAML configuration |
| `--epochs` | `50` (from config) | Override training epochs |
| `--batch_size` | `32` (from config) | Override DataLoader batch size |
| `--limit_batches` | `None` | Cap batches per epoch (smoke testing) |
| `--log_interval` | `5` | Batch logging frequency |
| `--resume` | `False` | Resume from `checkpoints/source_resume.pt` |

**Outputs:**
- `checkpoints/source_model.pt` — lightweight weights-only checkpoint saved after Epoch 2 warmup when composite validation score (`0.6·ActiveAcc + 0.4·SlotAcc − 0.1·OccMAE`) improves.
- `checkpoints/source_resume.pt` — full resumable checkpoint (`model` + `optimizer` + `scheduler` + `scaler` + `best_val_score`) saved every epoch.

### 4. Source-Free Target Adaptation (WiMANS)

Adapt the pre-trained encoder to the unlabeled WiMANS target domain (`environment="meeting_room"`, `wifi_band="2.4GHz"`):

```bash
python -m src.adaptation.run_adaptation
```

Optional CLI overrides:

```bash
python -m src.adaptation.run_adaptation --config configs/default_config.yaml \
    --epochs 30 --batch_size 32 --checkpoint checkpoints/source_model.pt
```

- Automatically splits the target domain by session (`70%` `target_adapt` / `30%` held-out `target_test`, `session_overlap=0`).
- Freezes `slot_head` (`requires_grad=False`) and keeps `BatchNorm1d/2d` layers in `.eval()` mode, while optimizing `backbone` + `rot_head` with CUDA AMP when on GPU.
- Enforces `verify_classifier_frozen()` post-adaptation and writes:
  - `checkpoints/adapted_model.pt` — adapted model weights
  - `results/adaptation_history.json` — per-epoch loss, entropy, diversity, rotation, confidence, and occupancy telemetry

### 5. Evaluation & Benchmarking (Tables 1, 2, and 3)

Evaluate `checkpoints/source_model.pt` and `checkpoints/adapted_model.pt` on the held-out 30% `target_test` sessions and export all tables and plots:

```bash
# Run all three WiMANS protocols and export all LaTeX tables:
python -m src.evaluation.benchmark --all-protocols --export-latex
```

Optional `MU-SHOT-Fi` closed-set values (Table 2) and external datasets (Table 3):

```bash
python -m src.evaluation.benchmark --all-protocols --export-latex \
    --mushotfi-slot-acc <SLOT_ACC> --mushotfi-occ-mae <OCC_MAE> --mushotfi-macro-f1 <MACRO_F1> \
    --ehunam-dir data/raw/EHUNAM \
    --csibfi-dir data/raw/CSI-BFI-HAR
```

**CLI flags (`src/evaluation/benchmark.py`):**

| Flag | Default | Description |
|---|---|---|
| `--config` | `configs/default_config.yaml` | Path to YAML config |
| `--protocol` | `partial_75` | `closed_set`, `partial_75`, or `partial_50` |
| `--all-protocols` | `False` | Evaluate `closed_set`, `partial_75`, and `partial_50` together |
| `--checkpoint` | `checkpoints/adapted_model.pt` | Adapted CAPA-Fi checkpoint |
| `--source-checkpoint` | `checkpoints/source_model.pt` | Source-only checkpoint |
| `--samples` | `64` | Number of evaluation samples |
| `--mushotfi-slot-acc` | `None` | Published closed-set `MU-SHOT-Fi` Slot Accuracy |
| `--mushotfi-occ-mae` | `None` | Published closed-set `MU-SHOT-Fi` Occupancy MAE |
| `--mushotfi-macro-f1` | `None` | Published closed-set `MU-SHOT-Fi` Macro-F1 |
| `--ehunam-dir` | `None` | Root directory for `EHUNAM` `.npy` files (`<activity_or_combo>/*.npy`) |
| `--csibfi-dir` | `None` | Root directory for `CSI-BFI-HAR` `.npy` files (`<activity>/*.npy`) |
| `--export-latex` | `False` | Export `table_1_wimans.tex`, `table_2_mushotfi_comparison.tex`, `table_3_external_datasets.tex`, and `benchmark_variables.tex` |

**Outputs (`results/`):**
- `results/benchmark_{protocol}.json` — `table_1_wimans`, `table_2_mushotfi_comparison`, `table_3_external_datasets`, and `capa_fi_metrics`
- `results/benchmark_{protocol}.png` — 2×2 subplot (confusion matrix, method comparison, occupancy MAE, convergence/support)
- `results/confusion_matrix_{protocol}.png` — normalized confusion matrix heatmap
- `results/table_1_wimans.tex`, `results/table_2_mushotfi_comparison.tex`, `results/table_3_external_datasets.tex`, `results/benchmark_variables.tex` (with `--export-latex`)

### 6. Checkpoint Quick-Start & Offline/Synthetic Smoke Test

If you already have `checkpoints/source_model.pt`, skip directly to adaptation and evaluation:

```bash
python -m src.adaptation.run_adaptation
python -m src.evaluation.benchmark --all-protocols --export-latex
```

If you already have `checkpoints/adapted_model.pt`, skip directly to benchmarking:

```bash
python -m src.evaluation.benchmark --protocol partial_75 --checkpoint checkpoints/adapted_model.pt --samples 64
```

To validate the pipeline offline without downloading the 49.3 GB WiMANS dataset (all stages fall back automatically to synthetic CSI tensors):

```bash
python -m src.models.train_source --epochs 1 --batch_size 4 --limit_batches 3
python -m src.adaptation.run_adaptation --epochs 2 --limit_batches 2
python -m src.evaluation.benchmark --protocol partial_75 --samples 16
```

> **Warning**: Synthetic fallback outputs are statistically random and must only be used to verify code execution, never reported as real experimental results.

---

## Guide B: Live Demo Pipeline (Real-Time / Target-Device CSI)

Use this guide when running CAPA-Fi in a live target environment (e.g., streaming ESP32 CSI captures or custom target recordings) on top of an already-trained source checkpoint.

### 1. Prerequisites

- A trained source checkpoint: `checkpoints/source_model.pt` (or exported `.pkl` for the standalone ESP32 demo app).
- Python environment with dependencies installed (`pip install -r requirements.txt`; install `pyserial` if reading ESP32 over USB serial).
- Target CSI input source: live UDP/serial ESP32 packets (`[T, Tx, Rx, S]` / `[T, S]`), captured `.csv`/`.txt`/`.npy` files, or pre-windowed `[B, 3, 3000, 30]` tensors.

### 2. Data Formatting Contract

`HARModel` and `CAPAFiAdaptationEngine` require target windows shaped as `[B, C=3, T=3000, S=30]` (`torch.float32`), normalized with per-sample, per-channel z-score normalization over the `T × S` axes:

```python
mean = x.mean(dim=(-2, -1), keepdim=True)
std = x.std(dim=(-2, -1), keepdim=True)
x_norm = (x - mean) / (std + 1e-5)
```

Wrap unlabeled target windows in any `DataLoader` yielding `(x,)`, `[x]`, a `dict` (`"x"` / `"x_csi"` / `"x_target"`), or bare `x` tensors — `TargetAdaptationTrainer.adapt_epoch()` unpacks all of those formats directly.

### 3. Live Source-Free Adaptation

Load the trained source checkpoint and adapt `backbone` + `rot_head` to unlabeled target windows without touching `slot_head`:

```python
import yaml
import torch
from torch.utils.data import DataLoader, TensorDataset
from src.models.har_model import HARModel
from src.adaptation.trainer import CAPAFiAdaptationEngine

with open("configs/default_config.yaml", "r", encoding="utf-8") as f:
    raw_cfg = yaml.safe_load(f)

adapt_cfg = dict(raw_cfg["adaptation"])
adapt_cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
adapt_cfg["total_classes"] = raw_cfg["model"]["total_classes"]

model = HARModel.from_config(raw_cfg)
model.load_checkpoint("checkpoints/source_model.pt")
state_before = {n: p.clone().detach().cpu() for n, p in model.slot_head.named_parameters()}

# Example unlabeled target windows: [N, 3, 3000, 30]
x_target_windows = torch.randn(16, 3, 3000, 30)  # replace with normalized target CSI windows
target_loader = DataLoader(TensorDataset(x_target_windows), batch_size=8, shuffle=True)

engine = CAPAFiAdaptationEngine(model=model, config=adapt_cfg)
history = engine.adapt(target_loader, epochs=5, save_path="checkpoints/adapted_model.pt", verbose=True)
assert engine.verify_classifier_frozen(state_before)
```

For ESP32 hardware captures (CSV/TXT/NPY, UDP, serial, or 1–3 receiver boards), you can also use the standalone demo runner [`src/esp32_live_demo.py`](src/esp32_live_demo.py):

```bash
# Export checkpoints/source_model.pt to .pkl once:
python -m src.esp32_live_demo --export-pkl checkpoints/source_model.pkl --from-pt checkpoints/source_model.pt

# Launch the interactive Tkinter + Matplotlib live demo UI:
python -m src.esp32_live_demo --source-pkl checkpoints/source_model.pkl --source simulate
# Or stream from 3 ESP32 receivers over UDP:
python -m src.esp32_live_demo --source-pkl checkpoints/source_model.pkl --source udp --udp-port 5500 --num-rx 3
```

### 4. Live Inference & Visualization

Run inference on an incoming `[B, 3, 3000, 30]` target window and decode active user count and activity labels from the `[B, 6, 7]` logits:

```python
import torch
from src.dataset import CLASS_NAMES

model.eval()
device = next(model.parameters()).device
with torch.no_grad():
    logits, _ = model(x_target_windows[:1].to(device))  # [1, 6, 7]
    probs = torch.softmax(logits, dim=-1)[0]             # [6, 7]
    pred_slots = probs.argmax(dim=-1)                    # [6]

active_count = int((pred_slots != 0).sum().item())
activities = [
    (slot_idx + 1, CLASS_NAMES[int(cls_id)], float(probs[slot_idx, cls_id]))
    for slot_idx, cls_id in enumerate(pred_slots)
    if int(cls_id) != 0
]
print(f"Estimated Occupancy: {active_count} / 6 | Activities: {activities}")
```

When ground-truth `target_slots` are available for validation, apply `match_slots_hungarian(logits, target_slots)` from [`src/evaluation/metrics.py`](src/evaluation/metrics.py) before computing accuracy/F1.

---

## Guide C: Running the Project on Kaggle GPU

Run the full training, adaptation, and cross-dataset evaluation pipeline on Kaggle Cloud GPU without storing large datasets in Git or locally.

### 1. Clone the Repository in a Kaggle Notebook

Enable **Accelerator: GPU T4/P100** and **Internet** in the Kaggle notebook settings, then clone the repository and install dependencies:

```python
!git clone https://github.com/<your-username>/CAPA-Fi.git /kaggle/working/CAPA-Fi
%cd /kaggle/working/CAPA-Fi
!pip install -q -r requirements.txt
!pip install -q huggingface_hub pyyaml scipy
!mkdir -p data/raw/WiMANS
!ln -sf /kaggle/input/wimans/* data/raw/WiMANS/
```

### 2. Attach WiMANS Dataset

In the Kaggle notebook right sidebar, click **Add Input**, search for **`wimans`** (`shuokanghuang/wimans`), and click **Add**.
- [`src/dataset.py`](src/dataset.py) automatically locates `annotation.csv` under `/kaggle/input` and stores preprocessed `float16` tensors in `/tmp/capa_fi_cache` (keeping `/kaggle/working` free for checkpoints and results).

### 3. Download `CSI-BFI-HAR` (Dataset-2 Multi-Subject CSI)

Run this cell inside your Kaggle notebook to pull only the simultaneous multi-subject CSI traces into `/kaggle/working/data/raw/CSI-BFI-HAR`:

```python
!pip install -q huggingface_hub
from huggingface_hub import HfApi, snapshot_download

api = HfApi()
files = api.list_repo_files("foysalhaque/CSI-BFI-HAR-Dataset", repo_type="dataset")
print("Top-level folders:", sorted({f.split("/")[0] for f in files if "/" in f}))

# Download only the CSI/ folders (skip BFI/ to save disk space)
# Replace HAR-7..HAR-12 if you want a specific subset
snapshot_download(
    repo_id="foysalhaque/CSI-BFI-HAR-Dataset",
    repo_type="dataset",
    allow_patterns=["HAR-*/CSI/*"],
    local_dir="/kaggle/working/data/raw/CSI-BFI-HAR",
)
```

### 4. Download & Add `EHUNAM` in `/kaggle/input`

1. Download the EHUNAM dataset from Figshare:
   `https://springernature.figshare.com/articles/dataset/EHUNAM_a_WiFi_CSI-based_dataset_for_human_and_machine_sensing/28541225`
2. Upload the extracted `<activity_or_combo>/*.npy` folders as a private/public Kaggle Dataset, then attach it to your notebook via **Add Input** so it mounts at `/kaggle/input/<your-ehunam-npy-folder>`.

### 5. Run Source Training & Target Adaptation

```python
!python -m src.models.train_source --config configs/default_config.yaml
!python -m src.adaptation.run_adaptation --config configs/default_config.yaml
```

*(If a Kaggle session stops during source training, resume from `checkpoints/source_resume.pt` with `--resume`.)*

### 6. Run the Full Benchmark & Export LaTeX Tables

```python
!python -m src.evaluation.benchmark --all-protocols --export-latex \
    --mushotfi-slot-acc <SLOT_ACC> --mushotfi-occ-mae <OCC_MAE> --mushotfi-macro-f1 <MACRO_F1> \
    --ehunam-dir /kaggle/input/<your-ehunam-npy-folder> \
    --csibfi-dir /kaggle/working/data/raw/CSI-BFI-HAR
```

> **Note:** [`ExternalCSIDataset`](src/dataset_external.py) expects immediate `<activity>/` (or `<activity1+activity2>/` for EHUNAM) subdirectories containing `*.npy` files under each passed directory. Ensure `--ehunam-dir` and `--csibfi-dir` point to the folder level holding those activity directories.

---

## Configuration Reference (`configs/default_config.yaml`)

| Section | Key | Default | Description |
|---|---|---|---|
| `system` | `seed` | `42` | Global RNG seed |
| `system` | `device` | `cuda` | Compute device (falls back to CPU if no CUDA) |
| `system` | `num_workers` | `4` | DataLoader worker processes |
| `data` | `window_size_T` | `3000` | CSI temporal window (3 sec at 1000 Hz) |
| `data` | `subcarriers_S` | `30` | OFDM subcarrier count (Intel 5300) |
| `data` | `channels_C` | `3` | Antenna channel pairs (Tx×Rx) |
| `data` | `protocol` | `partial_75` | Default evaluation protocol |
| `model` | `max_users_M` | `6` | Concurrent user prediction slots |
| `model` | `total_classes` | `7` | `K + 1` classes (6 activities + `NO_PERSON`) |
| `model` | `latent_dim_D` | `256` | Backbone embedding dimension `D` |
| `model` | `temporal_hidden_dim` | `128` | BiLSTM hidden dim per direction |
| `model` | `temporal_layers` | `2` | BiLSTM stacked layers |
| `model` | `spatial_channels` | `[32, 64, 128]` | CNN2D channel progression |
| `model` | `dropout` | `0.2` | CNN + BiLSTM dropout rate |
| `source_training` | `epochs` | `50` | Source training epochs |
| `source_training` | `batch_size` | `32` | Source DataLoader batch size |
| `source_training` | `learning_rate` | `1.0e-3` | Backbone + classifier LR |
| `source_training` | `learning_rate_rot_head` | `2.0e-3` | Rotation head LR (2× backbone) |
| `source_training` | `lambda_rot_source` | `0.15` | Rotation SSL weight in source loss |
| `source_training` | `no_person_weight` | `0.25` | Class `0` loss weight in `MatchedCrossEntropyLoss` |
| `source_training` | `source_env` / `source_band` | `classroom` / `5GHz` | WiMANS `annotation.csv` source domain filter |
| `adaptation` | `method` | `capa_fi` | Adaptation method (`capa_fi`, `mu_shot_fi`, `shot`, `source_only`) |
| `adaptation` | `target_env` / `target_band` | `meeting_room` / `2.4GHz` | WiMANS `annotation.csv` target domain filter |
| `adaptation` | `freeze_classifier` | `true` | Enforce `g_θ` `requires_grad=False` |
| `adaptation` | `epochs` | `30` | Target adaptation epochs |
| `adaptation` | `batch_size` | `32` | Target DataLoader batch size |
| `adaptation` | `learning_rate_backbone` | `5.0e-6` | Backbone LR during adaptation |
| `adaptation` | `lambda_ent` | `1.0` | Entropy minimization weight |
| `adaptation` | `lambda_div` | `0.05` | Diversity maximization weight |
| `adaptation` | `lambda_rot` | `0.30` | Rotation SSL weight during adaptation |
| `adaptation` | `tau_conf` | `0.15` | Confidence threshold for EMA mask updates |
| `adaptation` | `tau_thresh` | `0.08` | Category presence cutoff for `γ_k` |
| `adaptation` | `tau_temp` | `0.04` | Sigmoid gate temperature (cosine-annealed) |
| `adaptation` | `ema_decay_beta` | `0.90` | EMA smoothing factor for `μ_k` |
| `evaluation` | `output_dir` | `results/` | Benchmark output directory |

---

## Repository Structure

```text
CAPA-Fi/
├── configs/
│   └── default_config.yaml               # All system hyperparameters
├── checkpoints/
│   ├── source_model.pt                   # Best source weights-only checkpoint
│   ├── source_resume.pt                  # Epoch-level resumable source checkpoint
│   └── adapted_model.pt                  # Output of run_adaptation.py
├── results/
│   ├── benchmark_{protocol}.json         # Table 1, Table 2, Table 3 & metrics JSON
│   ├── benchmark_{protocol}.png          # 2×2 benchmark summary figure
│   ├── confusion_matrix_{protocol}.png   # Normalized confusion matrix heatmap
│   ├── table_1_wimans.tex                # LaTeX Table 1 (--export-latex)
│   ├── table_2_mushotfi_comparison.tex   # LaTeX Table 2 (--export-latex)
│   ├── table_3_external_datasets.tex     # LaTeX Table 3 (--export-latex)
│   ├── benchmark_variables.tex           # LaTeX \newcommand macros (--export-latex)
│   └── adaptation_history.json           # Per-epoch adaptation telemetry
├── data/
│   ├── README.md                         # Dataset setup notes (WiMANS, EHUNAM, CSI-BFI-HAR)
│   └── raw/WiMANS/                       # WiMANS .npy files + annotation.csv (gitignored)
├── docs/
│   ├── ARCHITECTURE.md                   # Architecture, tensor contracts, loss derivations
│   └── LEARNING_GUIDE.md                 # Beginner-friendly module walkthrough
├── src/
│   ├── dataset.py                        # WiMANS loader + session-grouped domain splits
│   ├── dataset_external.py               # ExternalCSIDataset (EHUNAM & CSI-BFI-HAR)
│   ├── esp32_live_demo.py                # Standalone ESP32 cleaning, adaptation & UI demo
│   ├── models/
│   │   ├── backbone.py                   # SpatialTemporalBackbone (CNN2D + BiLSTM + mean/max proj)
│   │   ├── classifier.py                 # MultiSlotLinear (frozen during adaptation)
│   │   ├── rotation_head.py              # BinaryRotationMLP (SSL auxiliary head)
│   │   ├── har_model.py                  # HARModel (unified wrapper + checkpoint I/O)
│   │   ├── matcher.py                    # Vectorized HungarianMatcher (non-differentiable)
│   │   ├── losses.py                     # Vectorized MatchedCrossEntropyLoss, SourceTrainingLoss
│   │   └── train_source.py               # Source pre-training entry point (AMP + composite score)
│   ├── adaptation/
│   │   ├── confidence_masking.py         # w_i, γ_k, p_occ, CategoryMaskEngine
│   │   ├── loss_engine.py                # CAPAFiLossEngine (L_ent + L_div + L_rot)
│   │   ├── trainer.py                    # TargetAdaptationTrainer / CAPAFiAdaptationEngine
│   │   ├── run_adaptation.py             # Adaptation CLI entry point
│   │   └── mock_inputs.py                # MockHARModel for offline unit testing
│   ├── evaluation/
│   │   ├── metrics.py                    # Hungarian matching, per-class F1 & evaluate_dataloader
│   │   └── benchmark.py                  # 3-table benchmark runner, visualizers, LaTeX export
│   └── utils/
│       ├── augmentation.py               # CSIAugmentor + individual augmentation functions
│       └── download_data.py              # WiMANS Kaggle auto-resume downloader
├── tests/
│   └── test_capa_fi.py                   # Full test suite (83 unit + integration tests)
├── requirements.txt
└── README.md
```

---

## Running Tests

```bash
# Full test suite
pytest tests/test_capa_fi.py -v

# Filtered by topic
pytest tests/test_capa_fi.py -v -k "backbone"
pytest tests/test_capa_fi.py -v -k "adaptation"
pytest tests/test_capa_fi.py -v -k "benchmark"
```

---

## Detailed Documentation

- **[ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Complete architecture specification, tensor contracts, loss derivations, configuration reference, and design rationale
- **[LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md)** — Beginner-friendly walkthrough of every module with code examples, mental models, and common questions
