# CAPA-Fi Data Directory

Raw datasets, preprocessed caches, and trained weights are intentionally excluded from Git via `.gitignore` so the repository stays lightweight (`< 2 MB`).

## Expected Local Directory Layout

```text
data/
├── README.md                 # Tracked setup & download guide
├── raw/
│   ├── WiMANS/               # annotation.csv + WiMANS .npy files
│   ├── EHUNAM/               # Class folders (<activity_or_combo>/*.npy)
│   └── CSI-BFI-HAR/          # Class folders (<activity>/*.npy)
└── cache/                    # Optional float16 preprocessed cache
```

## 1. WiMANS (Primary Source & Target Domain Dataset)

- **Kaggle Dataset:** `shuokanghuang/wimans`
- **Local download helper:**
  ```bash
  python -m src.utils.download_data --target-dir data/raw/WiMANS
  ```
  This links/copies all `.npy` files and `annotation.csv` into `data/raw/WiMANS/`.
- **Kaggle Notebook Usage:** Attach `shuokanghuang/wimans` via **Add Input**. `src/dataset.py` automatically searches `/kaggle/input` for `annotation.csv`.

## 2. External Generalization Datasets (`src/dataset_external.py`)

Use `ExternalCSIDataset` in `src/dataset_external.py` to standardize external CSI/BFI `.npy` tensors to the WiMANS `[3, 3000, 30]` contract:

- **EHUNAM:** Place extracted `.npy` files under `data/raw/EHUNAM/<activity_or_combo>/*.npy` (supports single-user e.g. `walk` and multi-user e.g. `walk+sit`), then load via `ExternalCSIDataset.from_ehunam(...)`.
- **CSI-BFI-HAR (`foysalhaque/CSI-BFI-HAR-Dataset`):** Place extracted `.npy` files under `data/raw/CSI-BFI-HAR/<activity>/*.npy` (or stream `Dataset-2/**/CSI/*` to `/tmp/CSI-BFI-HAR` on Kaggle via `huggingface_hub.snapshot_download`), then load via `ExternalCSIDataset.from_csi_bfi_har(...)`.
