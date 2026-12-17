"""
CAPA-Fi: External Generalization Datasets (EHUNAM & CSI-BFI-HAR)

Standardizes external CSI / BFI datasets to the exact WiMANS model contract:
    x:            FloatTensor [C, T, S] = [3, 3000, 30]
    target_slots: LongTensor  [M]       = [6] (0 = NO_PERSON, 1..6 = Activities)
"""

from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.dataset import ACTIVITY_TO_CLASS, _normalize_act_token


def _align_to_wimans_contract(
    raw: np.ndarray,
    in_channels: int = 3,
    fixed_length: int = 3000,
    subcarriers: int = 30,
    eps: float = 1e-5,
) -> np.ndarray:
    """
    Convert arbitrary 2D/3D/4D CSI or BFI arrays into normalized float32 [3, 3000, 30].
    Uses bilinear interpolation for Time and Subcarriers so different sampling rates
    and bandwidths (e.g., 52/56/114 subcarriers) align smoothly to WiMANS physics.
    """
    arr = np.asarray(raw)
    if np.iscomplexobj(arr):
        arr = np.abs(arr)
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    # 1. Standardize layout to [C, T, S]
    if arr.ndim == 2:
        # [T, S] single-stream -> [1, T, S]
        arr = arr[None, :, :]
    elif arr.ndim == 3:
        # If shape looks like [T, C, S], transpose to [C, T, S]
        if arr.shape[0] > arr.shape[1] and arr.shape[1] <= 16:
            arr = np.transpose(arr, (1, 0, 2))
    elif arr.ndim == 4:
        # [T, Tx, Rx, S] -> [Tx*Rx, T, S]
        t_raw, tx, rx, s_raw = arr.shape
        arr = np.transpose(arr.reshape(t_raw, tx * rx, s_raw), (1, 0, 2))
    else:
        raise ValueError(f"Expected 2D/3D/4D array, got shape {arr.shape}")

    # 2. Align spatial/angle channels to in_channels (3)
    c_raw, t_raw, s_raw = arr.shape
    if c_raw > in_channels:
        arr = arr[:in_channels]
    elif c_raw < in_channels:
        reps = (in_channels + c_raw - 1) // c_raw
        arr = np.tile(arr, (reps, 1, 1))[:in_channels]

    # 3. Fast bilinear resampling of (T, S) -> (3000, 30)
    if t_raw != fixed_length or s_raw != subcarriers:
        ten = torch.from_numpy(arr).unsqueeze(0)  # [1, C, T, S]
        ten = F.interpolate(
            ten,
            size=(fixed_length, subcarriers),
            mode="bilinear",
            align_corners=False,
        )
        arr = ten.squeeze(0).numpy()

    # 4. Per-channel Z-score normalization (mean=0, std=1)
    mean = arr.mean(axis=(1, 2), keepdims=True)
    std = arr.std(axis=(1, 2), keepdims=True)
    return np.ascontiguousarray((arr - mean) / (std + eps), dtype=np.float32)


class ExternalCSIDataset(Dataset):
    """
    Dataset loader for cross-dataset generalization experiments
    (EHUNAM, CSI-BFI-HAR) with zero dependency on WiMANS annotation.csv.
    """

    def __init__(
        self,
        file_paths: Sequence[Path],
        targets: Sequence[Sequence[int]],
        fixed_length: int = 3000,
        num_slots: int = 6,
        in_channels: int = 3,
        subcarriers: int = 30,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ):
        self.file_paths = list(file_paths)
        self.num_slots = num_slots
        self.fixed_length = fixed_length
        self.in_channels = in_channels
        self.subcarriers = subcarriers
        self.transform = transform

        # Precompute left-packed [N, M] target matrix once in __init__
        self.targets = np.zeros((len(self.file_paths), num_slots), dtype=np.int64)
        for i, acts in enumerate(targets):
            for slot_idx, cls_id in enumerate(acts[:num_slots]):
                self.targets[i, slot_idx] = cls_id

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = np.load(str(self.file_paths[idx]))
        arr = _align_to_wimans_contract(
            raw,
            in_channels=self.in_channels,
            fixed_length=self.fixed_length,
            subcarriers=self.subcarriers,
        )
        x = torch.from_numpy(arr)
        if self.transform is not None:
            x = self.transform(x)
        y = torch.from_numpy(self.targets[idx])
        return x, y

    @classmethod
    def from_ehunam(
        cls,
        root_dir: Union[str, Path] = "data/raw/EHUNAM",
        **kwargs,
    ) -> "ExternalCSIDataset":
        """
        Loads EHUNAM .npy files organized as:
            data/raw/EHUNAM/<activity_or_combo>/*.npy
        Supports single-user ('walk') and multi-user ('walk+sit') folder names.
        """
        root = Path(root_dir)
        if not root.exists():
            raise FileNotFoundError(f"EHUNAM root directory not found: {root}")

        files: List[Path] = []
        targets: List[List[int]] = []

        for class_dir in sorted(root.iterdir()):
            if not class_dir.is_dir():
                continue
            raw_tokens = class_dir.name.strip().lower().split("+")
            parsed: List[int] = []
            valid = True
            for tok in raw_tokens:
                norm = _normalize_act_token(tok)
                if norm not in ACTIVITY_TO_CLASS:
                    valid = False
                    break
                cls_id = ACTIVITY_TO_CLASS[norm]
                if cls_id > 0:
                    parsed.append(cls_id)

            if not valid:
                continue

            for npy_file in sorted(class_dir.rglob("*.npy")):
                files.append(npy_file)
                targets.append(parsed)

        if not files:
            raise FileNotFoundError(f"No valid EHUNAM .npy files found under {root}")
        return cls(file_paths=files, targets=targets, **kwargs)

    @classmethod
    def from_csi_bfi_har(
        cls,
        root_dir: Union[str, Path] = "data/raw/CSI-BFI-HAR",
        **kwargs,
    ) -> "ExternalCSIDataset":
        """
        Loads CSI-BFI-HAR .npy files organized as:
            data/raw/CSI-BFI-HAR/<activity>/*.npy
        Automatically resamples BFI angle/subcarrier grids to [3, 3000, 30].
        """
        root = Path(root_dir)
        if not root.exists():
            raise FileNotFoundError(f"CSI-BFI-HAR root directory not found: {root}")

        files: List[Path] = []
        targets: List[List[int]] = []

        for class_dir in sorted(root.iterdir()):
            if not class_dir.is_dir():
                continue
            norm = _normalize_act_token(class_dir.name)
            if norm not in ACTIVITY_TO_CLASS:
                continue
            cls_id = ACTIVITY_TO_CLASS[norm]
            acts = [cls_id] if cls_id > 0 else []

            for npy_file in sorted(class_dir.rglob("*.npy")):
                files.append(npy_file)
                targets.append(acts)

        if not files:
            raise FileNotFoundError(f"No valid CSI-BFI-HAR .npy files found under {root}")
        return cls(file_paths=files, targets=targets, **kwargs)
