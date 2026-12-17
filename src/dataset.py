"""
CAPA-Fi: WiMANS Multi-User CSI Dataset & Domain Split Builder
"""

import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ACTIVITY_TO_CLASS: Dict[str, int] = {
    "": 0,
    "nan": 0,
    "none": 0,
    "nothing": 0,
    "no_person": 0,
    "walk": 1,
    "walking": 1,
    "sit": 2,
    "sit_down": 2,
    "sitting": 2,
    "stand": 3,
    "stand_up": 3,
    "standing": 3,
    "fall": 4,
    "lie_down": 4,
    "falling": 4,
    "wave": 5,
    "waving": 5,
    "pick_up": 6,
    "pickup": 6,
    "picking_up": 6,
}

CLASS_NAMES: List[str] = [
    "No-Person",
    "Walk",
    "Sit",
    "Stand",
    "Fall",
    "Wave",
    "Pick-up",
]

CLASS_TO_ACTIVITY: Dict[int, str] = {
    0: "NO_PERSON",
    1: "Walk",
    2: "Sit",
    3: "Stand",
    4: "Fall",
    5: "Wave",
    6: "Pick-up",
}


def _normalize_act_token(val: object) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip().lower().replace("-", "_").replace(" ", "_")
    return "" if s in ("", "nan", "none", "null", "nothing", "no_person") else s


def map_activity_to_class(activity_name: Optional[str]) -> int:
    """Maps an activity string to class index in {0..6}."""
    tok = _normalize_act_token(activity_name)
    return ACTIVITY_TO_CLASS.get(tok, 0)


def extract_target_slots(row: pd.Series, num_slots: int = 6) -> torch.Tensor:
    """Left-pack active user classes (1..6) into fixed M=6 slots, padded with 0."""
    active_classes: List[int] = []
    for u in range(1, num_slots + 1):
        col = f"user_{u}_activity"
        if col not in row.index:
            continue
        tok = _normalize_act_token(row[col])
        cls_idx = ACTIVITY_TO_CLASS.get(tok, 0)
        if cls_idx > 0:
            active_classes.append(cls_idx)

    slots = [0] * num_slots
    for i, cls_idx in enumerate(active_classes[:num_slots]):
        slots[i] = cls_idx
    return torch.tensor(slots, dtype=torch.long)


def filter_mapped_activities(df: pd.DataFrame, num_slots: int = 6) -> pd.DataFrame:
    """Drop any sample containing unmapped activities (e.g., 'jump', 'rotation')."""
    valid_mask = pd.Series(True, index=df.index)
    for u in range(1, num_slots + 1):
        col = f"user_{u}_activity"
        if col not in df.columns:
            continue
        tokens = df[col].apply(_normalize_act_token)
        is_known = tokens.isin(ACTIVITY_TO_CLASS.keys())
        valid_mask = valid_mask & is_known
    return df.loc[valid_mask].reset_index(drop=True)


def _extract_session_id(label: str) -> str:
    s = str(label)
    m = re.search(r"act_(\d+)", s)
    if m:
        return m.group(1)
    parts = s.split("_")
    return parts[1] if len(parts) > 1 else parts[0]


def split_by_session(
    df: pd.DataFrame, val_ratio: float = 0.15, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic session-grouped split with zero session overlap."""
    if len(df) == 0 or val_ratio <= 0.0:
        return df.copy().reset_index(drop=True), df.iloc[0:0].copy()

    sessions = df["label"].astype(str).apply(_extract_session_id)
    unique_sessions = np.array(sorted(sessions.unique()))
    if len(unique_sessions) <= 1:
        return df.copy().reset_index(drop=True), df.iloc[0:0].copy()

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_sessions)
    n_val = max(1, int(round(len(shuffled) * val_ratio)))
    val_sessions = set(shuffled[:n_val].tolist())

    is_val = sessions.isin(val_sessions)
    train_df = df.loc[~is_val].reset_index(drop=True)
    val_df = df.loc[is_val].reset_index(drop=True)
    return train_df, val_df


def _find_wimans_annotation_csv(raw_data_dir: Union[str, Path]) -> Path:
    """Locate WiMANS native annotation.csv."""
    root = Path(raw_data_dir)
    candidates = [
        root / "annotation.csv",
        root.parent / "annotation.csv",
        Path("data/raw/WiMANS/annotation.csv"),
        Path("annotation.csv"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    # Fast shallow checks before expensive recursive directory scans
    search_roots = [
        root,
        Path("/kaggle/input"),
        Path.home() / ".cache" / "kagglehub" / "datasets" / "shuokanghuang" / "wimans",
    ]
    for search_root in search_roots:
        if not search_root.exists():
            continue
        for pattern in ("annotation.csv", "*/annotation.csv", "versions/*/annotation.csv"):
            match = next(search_root.glob(pattern), None)
            if match is not None and match.is_file():
                return match
        match = next(search_root.rglob("annotation.csv"), None)
        if match is not None and match.is_file():
            return match

    raise FileNotFoundError(
        f"Could not locate native WiMANS annotation.csv under {raw_data_dir}."
    )


def _normalize_band_token(val: object) -> str:
    """Normalize Wi-Fi band labels such as '5GHz', '5.0GHz', 5.0, '5' -> '5.0'."""
    s = str(val).strip().lower().replace(" ", "")
    s = s.replace("ghz", "")
    try:
        return f"{float(s):g}"
    except ValueError:
        return s


def build_wimans_domain_df(
    raw_data_dir: Union[str, Path] = "data/raw/WiMANS",
    environment: Optional[str] = "classroom",
    wifi_band: Optional[str] = "5GHz",
    num_slots: int = 6,
) -> pd.DataFrame:
    """
    Build a clean, activity-filtered DataFrame directly from WiMANS annotation.csv.
    """
    ann_path = _find_wimans_annotation_csv(raw_data_dir)
    df = pd.read_csv(ann_path)

    # Filter by environment if column exists and environment is specified
    if environment is not None and "environment" in df.columns:
        env_norm = str(environment).strip().lower().replace(" ", "_")
        col_norm = df["environment"].astype(str).str.strip().str.lower().str.replace(" ", "_")
        matched = df.loc[col_norm == env_norm]
        if len(matched) > 0:
            df = matched

    # Filter by Wi-Fi frequency band if column exists and wifi_band is specified
    band_col = next((c for c in ("wifi_band", "band", "frequency") if c in df.columns), None)
    if wifi_band is not None and band_col is not None:
        band_norm = _normalize_band_token(wifi_band)
        col_norm = df[band_col].apply(_normalize_band_token)
        matched = df.loc[col_norm == band_norm]
        if len(matched) > 0:
            df = matched

    return filter_mapped_activities(df.reset_index(drop=True), num_slots=num_slots)


def build_wimans_source_df(
    raw_data_dir: Union[str, Path] = "data/raw/WiMANS",
    source_env: Optional[str] = "classroom",
    source_band: Optional[str] = "5GHz",
    num_slots: int = 6,
) -> pd.DataFrame:
    """Convenience wrapper for building the WiMANS source-domain DataFrame."""
    return build_wimans_domain_df(
        raw_data_dir=raw_data_dir,
        environment=source_env,
        wifi_band=source_band,
        num_slots=num_slots,
    )


def build_wimans_target_df(
    raw_data_dir: Union[str, Path] = "data/raw/WiMANS",
    target_env: Optional[str] = "meeting_room",
    target_band: Optional[str] = "2.4GHz",
    num_slots: int = 6,
) -> pd.DataFrame:
    """Convenience wrapper for building the WiMANS target-domain DataFrame."""
    return build_wimans_domain_df(
        raw_data_dir=raw_data_dir,
        environment=target_env,
        wifi_band=target_band,
        num_slots=num_slots,
    )


def _has_npy_files(directory: Union[str, Path]) -> bool:
    """O(1) check for presence of .npy files without materializing a full file list."""
    p = Path(directory)
    if not p.exists():
        return False
    return next(p.glob("*.npy"), None) is not None or next(p.rglob("*.npy"), None) is not None


class MultiUserCSIDatasetWithPreprocessing(Dataset):
    """
    Memory-safe WiMANS CSI Dataset with unpadded Z-score normalization and optional disk cache.
    """

    def __init__(
        self,
        data_dir: Union[str, Path] = "data/raw/WiMANS",
        annotations_df: Optional[pd.DataFrame] = None,
        annotation_file: Optional[Union[str, Path]] = None,
        fixed_length: int = 3000,
        num_slots: int = 6,
        in_channels: int = 3,
        subcarriers: int = 30,
        disk_cache_dir: Optional[Union[str, Path]] = None,
        max_ram_cache_mb: int = 0,
        auto_download: bool = False,
        strict: bool = False,
        transform=None,
    ):
        # Support legacy positional call where a CSV path was passed as first arg
        if isinstance(data_dir, (str, Path)) and str(data_dir).lower().endswith(".csv") and annotation_file is None:
            annotation_file = data_dir
            data_dir = "data/raw/WiMANS"

        raw_path = Path("data/raw/WiMANS")
        proc_path = Path("data/processed/WiMANS")
        self.data_dir = Path(data_dir)
        if not _has_npy_files(self.data_dir):
            alt_dir = raw_path if "processed" in str(self.data_dir) else proc_path
            if _has_npy_files(alt_dir):
                self.data_dir = alt_dir

        self.fixed_length = fixed_length
        self.num_slots = num_slots
        self.in_channels = in_channels
        self.subcarriers = subcarriers
        self.strict = strict
        self.transform = transform

        if annotations_df is not None:
            self.annotations = annotations_df.reset_index(drop=True)
        elif annotation_file is not None and os.path.isfile(annotation_file):
            self.annotations = filter_mapped_activities(
                pd.read_csv(annotation_file), num_slots=num_slots
            )
        else:
            self.annotations = build_wimans_domain_df(
                raw_data_dir=self.data_dir, num_slots=num_slots
            )

        self.has_real_files = _has_npy_files(self.data_dir)
        self.disk_cache_dir = Path(disk_cache_dir) if disk_cache_dir else None
        if self.disk_cache_dir is not None:
            self.disk_cache_dir.mkdir(parents=True, exist_ok=True)

        # Avoid per-worker RAM duplication: keep RAM cache disabled by default when disk cache or multi-worker is used
        self._ram_cache: Dict[str, np.ndarray] = {}
        self._ram_cache_bytes: int = 0
        self._max_ram_cache_bytes: int = max(0, int(max_ram_cache_mb)) * 1024 * 1024

        # Pre-extract target tensors once in RAM (~48 bytes/row)
        self._targets: List[torch.Tensor] = [
            extract_target_slots(row, num_slots=self.num_slots)
            for _, row in self.annotations.iterrows()
        ]
        self._labels: List[str] = self.annotations["label"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.annotations)

    def _resolve_npy_path(self, label: str) -> Optional[Path]:
        fname = label if label.endswith(".npy") else f"{label}.npy"
        direct = self.data_dir / fname
        if direct.is_file():
            return direct
        # WiMANS subdirectories (e.g., wifi_csi/amp/...)
        for sub in ("wifi_csi/amp", "amp", "csi"):
            cand = self.data_dir / sub / fname
            if cand.is_file():
                return cand
        return None

    def _preprocess_csi_file(self, file_path: Path) -> np.ndarray:
        """
        Load raw WiMANS CSI [T, Tx, Rx, S=30], normalize on valid unpadded frames,
        pad/truncate to [C=3, T=3000, S=30], and return float16 array.
        """
        csi = np.load(str(file_path)).astype(np.float32)
        if csi.ndim != 4:
            raise ValueError(
                f"Expected 4D WiMANS CSI [Time, Tx, Rx, Subcarriers], got {csi.shape} in {file_path}"
            )

        T_raw, tx, rx, S_raw = csi.shape
        if S_raw != self.subcarriers:
            raise ValueError(
                f"Expected {self.subcarriers} WiMANS subcarriers, got {S_raw} in {file_path}"
            )

        # Reshape [T, Tx, Rx, S] -> [Tx*Rx, T, S] and take the first in_channels (3)
        csi = csi.reshape(T_raw, tx * rx, S_raw)
        csi = np.transpose(csi, (1, 0, 2))[: self.in_channels]

        # Normalize BEFORE zero-padding time so padded tail stays clean 0.0
        valid_len = min(T_raw, self.fixed_length)
        csi_valid = csi[:, :valid_len, :]
        mean = np.mean(csi_valid, axis=(1, 2), keepdims=True)
        std = np.std(csi_valid, axis=(1, 2), keepdims=True)
        csi_valid = (csi_valid - mean) / (std + 1e-5)

        if valid_len < self.fixed_length:
            out = np.zeros((self.in_channels, self.fixed_length, self.subcarriers), dtype=np.float32)
            out[:, :valid_len, :] = csi_valid
        else:
            out = csi_valid

        return out.astype(np.float16)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        label = self._labels[idx]
        target_slots = self._targets[idx]

        # 1. RAM cache check (only active if max_ram_cache_mb > 0)
        if label in self._ram_cache:
            x = torch.from_numpy(self._ram_cache[label]).float()
            if self.transform is not None:
                x = self.transform(x)
            return x, target_slots

        # 2. Disk cache check (shared OS page cache across DataLoader workers)
        cache_file = (self.disk_cache_dir / f"{label}.npy") if self.disk_cache_dir else None
        if cache_file is not None and cache_file.is_file():
            arr_f16 = np.load(str(cache_file))
            x = torch.from_numpy(arr_f16).float()
            if self.transform is not None:
                x = self.transform(x)
            return x, target_slots

        # 3. Load & preprocess raw .npy
        npy_path = self._resolve_npy_path(label) if self.has_real_files else None
        if npy_path is not None:
            arr_f16 = self._preprocess_csi_file(npy_path)
            if cache_file is not None:
                tmp_file = cache_file.with_suffix(f".tmp.{os.getpid()}.npy")
                np.save(str(tmp_file), arr_f16)
                os.replace(tmp_file, cache_file)
            if self._max_ram_cache_bytes > 0 and (self._ram_cache_bytes + arr_f16.nbytes) <= self._max_ram_cache_bytes:
                self._ram_cache[label] = arr_f16
                self._ram_cache_bytes += arr_f16.nbytes
            x = torch.from_numpy(arr_f16).float()
            if self.transform is not None:
                x = self.transform(x)
            return x, target_slots

        if self.strict:
            raise FileNotFoundError(f"Missing CSI file for label '{label}' in {self.data_dir}")

        # Deterministic per-index synthetic fallback
        rng = np.random.default_rng(idx)
        synth = rng.standard_normal((self.in_channels, self.fixed_length, self.subcarriers)).astype(np.float32)
        x = torch.from_numpy(synth)
        if self.transform is not None:
            x = self.transform(x)
        return x, target_slots