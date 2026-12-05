"""
CAPA-Fi: Multi-User CSI Dataset with Preprocessing

Loads WiMANS CSI data and extracts M=6 target slots from source_split.csv:
    x:            [C, T, S] = [3, 3000, 30]
    target_slots: [M] = [6] with values in {0..6}
                  0 = NO_PERSON
                  1..6 = defined project activity classes
"""

import os
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.utils.download_data import download_wimans_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# WiMANS Activity to Class Index mapping
# Config-defined 7 classes:
# 0 = NO_PERSON (unoccupied slot / background)
# 1..6 = The six activities from configs/default_config.yaml (1:Walk, 2:Sit, 3:Stand, 4:Fall, 5:Wave, 6:Pick-up)
ACTIVITY_TO_CLASS: Dict[str, int] = {
    # 0: NO_PERSON / background
    "no_person": 0,
    "none": 0,
    "nothing": 0,
    # 1: Walk
    "walk": 1,
    # 2: Sit
    "sit": 2,
    "sit_down": 2,
    # 3: Stand
    "stand": 3,
    "stand_up": 3,
    # 4: Fall / Lie down
    "fall": 4,
    "lie_down": 4,
    # 5: Wave
    "wave": 5,
    # 6: Pick-up
    "pick_up": 6,
    "pickup": 6,
}

CLASS_TO_ACTIVITY: Dict[int, str] = {
    0: "NO_PERSON",
    1: "Walk",
    2: "Sit",
    3: "Stand",
    4: "Fall",
    5: "Wave",
    6: "Pick-up",
}


def map_activity_to_class(activity_name: Optional[str]) -> int:
    """Maps an activity string to class index in {0..6}."""
    if activity_name is None or pd.isna(activity_name):
        return 0
    clean = str(activity_name).strip().lower()
    return ACTIVITY_TO_CLASS.get(clean, 0)


def extract_target_slots(row: pd.Series, num_slots: int = 6) -> torch.Tensor:
    """
    Extracts M target slots from the six user activity columns in source_split.csv:
    user_1_activity ... user_6_activity.

    Active users are placed into slots; remaining slots are padded with class 0 (NO_PERSON).

    Examples:
        0 users -> [NO_PERSON, NO_PERSON, NO_PERSON, NO_PERSON, NO_PERSON, NO_PERSON]
        1 user  -> [activity, NO_PERSON, NO_PERSON, NO_PERSON, NO_PERSON, NO_PERSON]
        2 users -> [act1, act2, NO_PERSON, NO_PERSON, NO_PERSON, NO_PERSON]
    """
    active_classes = []
    for i in range(1, 7):
        col = f"user_{i}_activity"
        if col in row and pd.notna(row[col]):
            act_str = str(row[col]).strip().lower()
            if act_str and act_str not in ("nan", ""):
                cls_idx = ACTIVITY_TO_CLASS.get(act_str, 0)
                if cls_idx > 0:
                    active_classes.append(cls_idx)

    # Pad remaining slots with 0 (NO_PERSON)
    slots = [0] * num_slots
    for idx, cls_idx in enumerate(active_classes[:num_slots]):
        slots[idx] = cls_idx

    return torch.tensor(slots, dtype=torch.long)


def _extract_session_id(label: str) -> str:
    """Extracts the recording session ID from a WiMANS clip label (e.g. act_12_3 -> '12')."""
    parts = str(label).split("_")
    return parts[1] if len(parts) > 1 else parts[0]


def filter_mapped_activities(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filters out any CSV row containing unmapped activity labels (e.g. 'jump', 'rotation')
    across user_1_activity .. user_6_activity so they are never silently mapped to class 0.
    """
    act_cols = [f"user_{i}_activity" for i in range(1, 7) if f"user_{i}_activity" in df.columns]
    if not act_cols or len(df) == 0:
        return df.reset_index(drop=True)

    valid_mask = pd.Series(True, index=df.index)
    for col in act_cols:
        series = df[col]
        non_null = series.notna()
        if non_null.any():
            cleaned = series[non_null].astype(str).str.strip().str.lower()
            is_unmapped = (cleaned != "") & (cleaned != "nan") & (~cleaned.isin(ACTIVITY_TO_CLASS))
            valid_mask.loc[cleaned.index[is_unmapped]] = False

    return df.loc[valid_mask].reset_index(drop=True)


def split_by_session(
    df: pd.DataFrame,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Deterministically splits an annotation DataFrame into (train_df, val_df) grouped by
    recording session ID (`row["label"].split("_")[1]`) so clips from the same session
    never leak across train/val or adapt/test splits.
    """
    if len(df) == 0:
        return df.reset_index(drop=True), df.iloc[0:0].copy()

    session_ids = df["label"].astype(str).map(_extract_session_id)
    unique_sessions = sorted(session_ids.unique())

    if len(unique_sessions) <= 1 or val_ratio <= 0.0:
        return df.reset_index(drop=True), df.iloc[0:0].copy()

    rng = np.random.default_rng(seed)
    shuffled_sessions = list(unique_sessions)
    rng.shuffle(shuffled_sessions)

    n_val = min(len(shuffled_sessions) - 1, max(1, int(round(len(shuffled_sessions) * val_ratio))))
    val_sessions = set(shuffled_sessions[:n_val])

    is_val = session_ids.isin(val_sessions)
    train_df = df.loc[~is_val].reset_index(drop=True)
    val_df = df.loc[is_val].reset_index(drop=True)
    return train_df, val_df


def _is_kaggle_env() -> bool:
    """Returns True when executing inside a Kaggle notebook/kernel environment."""
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or os.path.exists("/kaggle")


class MultiUserCSIDatasetWithPreprocessing(Dataset):
    """
    Multi-user CSI Dataset with preprocessing matching Member 1 and Member 2 contract:
        - Output x: [C, T, S] = [3, 3000, 30]
        - Output target_slots: [M] = [6]
    """

    def __init__(
        self,
        annotation_file: Optional[Union[str, Path, pd.DataFrame]] = None,
        data_dir: Optional[str] = None,
        fixed_length: int = 3000,
        num_slots: int = 6,
        in_channels: int = 3,
        subcarriers: int = 30,
        auto_download: bool = True,
        transform=None,
        strict: bool = False,
        annotations_df: Optional[pd.DataFrame] = None,
        use_cache: bool = True,
        cache_dir: Optional[str] = None,
        max_ram_cache_mb: int = 2048,
    ):
        self.annotation_file = annotation_file
        if annotations_df is not None:
            raw_annotations = annotations_df.copy()
        elif isinstance(annotation_file, pd.DataFrame):
            raw_annotations = annotation_file.copy()
        elif annotation_file is not None:
            raw_annotations = pd.read_csv(annotation_file)
        else:
            raise ValueError("Either annotation_file or annotations_df must be provided.")

        self.num_raw_rows = len(raw_annotations)
        self.annotations = filter_mapped_activities(raw_annotations)
        self.num_filtered_out = self.num_raw_rows - len(self.annotations)
        if self.num_filtered_out > 0:
            print(
                f"[Dataset] Filtered out {self.num_filtered_out} rows with unmapped activities "
                f"({len(self.annotations)}/{self.num_raw_rows} remaining)."
            )

        # Resolve dataset target path (seamlessly searching data/raw/WiMANS and data/processed/WiMANS)
        raw_path = PROJECT_ROOT / "data" / "raw" / "WiMANS"
        proc_path = PROJECT_ROOT / "data" / "processed" / "WiMANS"

        if data_dir is None:
            if raw_path.exists() and len(list(raw_path.glob("*.npy"))) > 0:
                data_dir = str(raw_path)
            elif proc_path.exists() and len(list(proc_path.glob("*.npy"))) > 0:
                data_dir = str(proc_path)
            else:
                data_dir = str(raw_path)

        self.data_dir = Path(data_dir)
        # If specified directory is empty, check alternative directory
        if not self.data_dir.exists() or len(list(self.data_dir.glob("*.npy"))) == 0:
            alt_dir = raw_path if "processed" in str(self.data_dir) else proc_path
            if alt_dir.exists() and len(list(alt_dir.glob("*.npy"))) > 0:
                self.data_dir = alt_dir

        self.fixed_length = fixed_length
        self.num_slots = num_slots
        self.in_channels = in_channels
        self.subcarriers = subcarriers
        self.transform = transform
        self.strict = strict

        # Configure preprocessed float16 cache (RAM and/or /tmp/capa_fi_cache on Kaggle)
        self.use_cache = use_cache
        self._ram_cache: Dict[str, np.ndarray] = {}
        self._ram_cache_bytes: int = 0
        self._max_ram_cache_bytes: int = max(0, int(max_ram_cache_mb)) * 1024 * 1024
        self.disk_cache_dir: Optional[Path] = None
        if self.use_cache:
            if cache_dir is not None:
                self.disk_cache_dir = Path(cache_dir)
            elif _is_kaggle_env() and not os.environ.get("PYTEST_CURRENT_TEST"):
                self.disk_cache_dir = Path("/tmp/capa_fi_cache")
            if self.disk_cache_dir is not None:
                self.disk_cache_dir.mkdir(parents=True, exist_ok=True)

        npy_count = len(list(self.data_dir.glob("*.npy"))) if self.data_dir.exists() else 0
        if npy_count > 0:
            print(f"[Dataset] Found {npy_count} real .npy files in {self.data_dir}.")
        else:
            # Trigger auto-download if dataset directory is missing or contains no .npy files
            if auto_download and not os.environ.get("PYTEST_CURRENT_TEST"):
                print(f"[Dataset] Target directory {self.data_dir} empty or missing. Initiating download...")
                try:
                    download_wimans_dataset(target_dir=self.data_dir)
                    npy_count = len(list(self.data_dir.glob("*.npy")))
                except Exception as e:
                    print(f"[Dataset] Auto-download failed or skipped ({e}). Falling back to synthetic generation.")
            if npy_count == 0:
                print(f"[Dataset] Warning: 0 .npy files in {self.data_dir}. Synthetic tensors will be used.")

    def __len__(self) -> int:
        return len(self.annotations)

    def _store_ram_cache(self, cache_key: str, arr_f16: np.ndarray) -> None:
        """Caches a preprocessed float16 array in RAM while respecting the memory budget."""
        if not self.use_cache or self._max_ram_cache_bytes <= 0 or cache_key in self._ram_cache:
            return
        nbytes = int(arr_f16.nbytes)
        if self._ram_cache_bytes + nbytes <= self._max_ram_cache_bytes:
            self._ram_cache[cache_key] = arr_f16
            self._ram_cache_bytes += nbytes

    def _preprocess_csi_file(self, file_path: Path) -> np.ndarray:
        """Loads and normalizes a raw .npy CSI file into shape [C, T, S] float32."""
        csi_tensor = np.load(str(file_path)).astype(np.float32)  # Raw: [Time, Tx, Rx, Subcarriers]

        # 1. Handle variable time lengths via padding or truncation to fixed_length (3000)
        current_length = csi_tensor.shape[0]
        if current_length < self.fixed_length:
            pad_size = self.fixed_length - current_length
            csi_tensor = np.pad(
                csi_tensor, ((0, pad_size), (0, 0), (0, 0), (0, 0)), mode="constant"
            )
        elif current_length > self.fixed_length:
            csi_tensor = csi_tensor[: self.fixed_length, :, :, :]

        # 2. Reshape from [Time, Tx, Rx, Subcarriers] to [Channels, Time, Subcarriers]
        time_steps, tx, rx, subcarriers = csi_tensor.shape
        channels = tx * rx
        csi_tensor = csi_tensor.reshape(time_steps, channels, subcarriers)
        csi_tensor = np.transpose(csi_tensor, (1, 0, 2))  # [Channels, Time, Subcarriers]

        # Ensure channel count matches in_channels (3)
        if csi_tensor.shape[0] > self.in_channels:
            csi_tensor = csi_tensor[: self.in_channels, :, :]
        elif csi_tensor.shape[0] < self.in_channels:
            pad_ch = self.in_channels - csi_tensor.shape[0]
            csi_tensor = np.pad(csi_tensor, ((0, pad_ch), (0, 0), (0, 0)), mode="constant")

        # 3. Standardized zero-mean, unit variance normalization per sample
        mean = np.mean(csi_tensor, axis=(1, 2), keepdims=True)
        std = np.std(csi_tensor, axis=(1, 2), keepdims=True)
        csi_tensor = (csi_tensor - mean) / (std + 1e-5)
        return csi_tensor

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.annotations.iloc[idx]
        sample_name = str(row["label"])

        # Target slots: [6]
        target_slots = extract_target_slots(row, num_slots=self.num_slots)

        cache_key = f"{sample_name}_{self.in_channels}_{self.fixed_length}_{self.subcarriers}"
        csi_tensor: Optional[np.ndarray] = None

        if self.use_cache and cache_key in self._ram_cache:
            csi_tensor = self._ram_cache[cache_key].astype(np.float32)
        elif self.use_cache and self.disk_cache_dir is not None:
            cache_file = self.disk_cache_dir / f"{cache_key}.npy"
            if cache_file.exists():
                cached_f16 = np.load(str(cache_file))
                self._store_ram_cache(cache_key, cached_f16)
                csi_tensor = cached_f16.astype(np.float32)

        if csi_tensor is None:
            file_path = self.data_dir / f"{sample_name}.npy"
            if file_path.exists():
                csi_tensor = self._preprocess_csi_file(file_path)
                if self.use_cache:
                    arr_f16 = np.ascontiguousarray(csi_tensor, dtype=np.float16)
                    if self.disk_cache_dir is not None:
                        cache_file = self.disk_cache_dir / f"{cache_key}.npy"
                        if not cache_file.exists():
                            tmp_file = self.disk_cache_dir / f"{cache_key}.{os.getpid()}.tmp.npy"
                            np.save(str(tmp_file), arr_f16)
                            os.replace(str(tmp_file), str(cache_file))
                    self._store_ram_cache(cache_key, arr_f16)
            else:
                if self.strict:
                    raise FileNotFoundError(
                        f"Sample '{sample_name}.npy' not found in {self.data_dir}. "
                        f"Real data required under strict=True. Please download via 'python -m src.utils.download_data'."
                    )
                # Synthetic fallback when .npy files are not yet on disk
                csi_tensor = np.random.randn(
                    self.in_channels, self.fixed_length, self.subcarriers
                ).astype(np.float32)

        if self.transform:
            csi_tensor = self.transform(csi_tensor)

        x = torch.from_numpy(np.ascontiguousarray(csi_tensor, dtype=np.float32))
        return x, target_slots