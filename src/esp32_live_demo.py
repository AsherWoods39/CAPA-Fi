"""
CAPA-Fi: Standalone ESP32 Live Demo Pipeline & UI

Separate target-domain live demo pipeline for ESP32 CSI hardware:
    1. Exclusive ESP32 CSI ingestion, cleaning, and preprocessing
       (CSV/Serial/UDP/NPY packet parsing, complex I/Q -> amplitude, null-subcarrier
       stripping, Hampel outlier clipping, optional sym4 DWT denoising, channel tiling,
       subcarrier interpolation -> S=30, temporal resampling -> T=3000, Z-score norm).
    2. Loads the final source HARModel stored as a `.pkl` file.
    3. Calls `CAPAFiAdaptationEngine` (`src/adaptation/trainer.py`) to adapt the
       model to the captured ESP32 target domain while keeping `slot_head` frozen.
    4. Runs real-time multi-user occupancy & activity inference with an interactive
       Tkinter + Matplotlib UI (or `--no-ui` headless CLI verification mode).

Usage:
    # Launch interactive UI:
    python -m src.esp32_live_demo --source-pkl checkpoints/source_model.pkl

    # Convert an existing .pt checkpoint to .pkl:
    python -m src.esp32_live_demo --export-pkl checkpoints/source_model.pkl --from-pt checkpoints/source_model.pt

    # Run headless end-to-end verification (e.g., simulated or captured ESP32 data):
    python -m src.esp32_live_demo --no-ui --source simulate --source-pkl checkpoints/source_model.pkl --epochs 3
"""

import argparse
import pickle
import queue
import re
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptation.trainer import CAPAFiAdaptationEngine
from src.models.har_model import HARModel

CLASS_NAMES: List[str] = [
    "No-Person",
    "Walk",
    "Sit",
    "Stand",
    "Fall",
    "Wave",
    "Pick-up",
]


# =============================================================================
# 1. Source Model (.pkl) Loading & Export
# =============================================================================

def export_checkpoint_to_pkl(pt_path: Path, pkl_path: Path) -> Path:
    """Convert a PyTorch `.pt` checkpoint into a `.pkl` source model artifact."""
    if not pt_path.is_file():
        raise FileNotFoundError(f"Source .pt checkpoint not found: {pt_path}")
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    pkl_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pkl_path, "wb") as f:
        pickle.dump(ckpt, f)
    return pkl_path


def load_adaptation_config(config_path: Path) -> Dict[str, Any]:
    """Load `configs/default_config.yaml` and flatten adaptation + model settings."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    adapt_cfg = dict(cfg.get("adaptation", {}))
    model_cfg = cfg.get("model", {})
    system_cfg = cfg.get("system", {})
    data_cfg = cfg.get("data", {})

    raw_device = str(system_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    if raw_device.startswith("cuda") and not torch.cuda.is_available():
        raw_device = "cpu"

    adapt_cfg["device"] = raw_device
    adapt_cfg["seed"] = int(system_cfg.get("seed", 42))
    adapt_cfg["num_classes"] = int(model_cfg.get("num_activity_classes_K", 6))
    adapt_cfg["total_classes"] = int(model_cfg.get("total_classes", 7))
    adapt_cfg["num_slots"] = int(model_cfg.get("max_users_M", 6))
    adapt_cfg["latent_dim"] = int(model_cfg.get("latent_dim_D", 256))
    adapt_cfg["channels"] = int(data_cfg.get("channels_C", 3))
    adapt_cfg["time_steps"] = int(data_cfg.get("window_size_T", 3000))
    adapt_cfg["subcarriers"] = int(data_cfg.get("subcarriers_S", 30))
    adapt_cfg["raw_config"] = cfg
    return adapt_cfg


def load_source_model_pkl(pkl_path: Path, config: Dict[str, Any]) -> HARModel:
    """
    Load the final trained source HARModel from a `.pkl` file.

    Supports:
        - Pickled `HARModel` nn.Module instance
        - Pickled or `torch.save` checkpoint dict with `backbone`, `classifier`, `rotation_head`
        - Flat `state_dict` or `{"state_dict": ...}` dict
    """
    if not pkl_path.is_file():
        raise FileNotFoundError(
            f"Source `.pkl` model not found at {pkl_path}. "
            f"Export one from a `.pt` checkpoint using `--export-pkl {pkl_path} --from-pt checkpoints/source_model.pt`."
        )

    try:
        with open(pkl_path, "rb") as f:
            obj = pickle.load(f)
    except Exception:
        obj = torch.load(str(pkl_path), map_location="cpu", weights_only=False)

    if isinstance(obj, torch.nn.Module):
        model = obj
        model.eval()
        return model

    if isinstance(obj, dict):
        model_cfg = obj.get("config") or config.get("raw_config")
        if model_cfg is not None:
            model = HARModel.from_config(model_cfg)
        else:
            model = HARModel(
                in_channels=config.get("channels", 3),
                latent_dim=config.get("latent_dim", 256),
                num_slots=config.get("num_slots", 6),
                total_classes=config.get("total_classes", 7),
                subcarriers=config.get("subcarriers", 30),
            )

        if "backbone" in obj and isinstance(obj["backbone"], dict):
            model.backbone.load_state_dict(obj["backbone"])
            model.classifier.load_state_dict(obj["classifier"])
            model.rotation_head.load_state_dict(obj["rotation_head"])
        elif "state_dict" in obj and isinstance(obj["state_dict"], dict):
            model.load_state_dict(obj["state_dict"], strict=False)
        else:
            model.load_state_dict(obj, strict=False)
        model.eval()
        return model

    raise ValueError(f"Unsupported object type inside {pkl_path}: {type(obj)}")


# =============================================================================
# 2. ESP32-Exclusive CSI Cleaning & Preprocessing Pipeline
# =============================================================================

_BRACKET_ARRAY_RE = re.compile(r"\[([^\[\]]+)\]")
_MAC_RE = re.compile(r"^[0-9a-fA-F]{2}(:[0-9a-fA-F]{2}){5}$")
_RX_TAG_RE = re.compile(r"^rx[_-]?\d+$", re.IGNORECASE)


def parse_esp32_packet_record(
    line: str,
) -> Optional[Tuple[Optional[str], Optional[int], np.ndarray]]:
    """
    Parse a single ESP32-CSI / ESP-CSI line into `(rx_id, seq_id, amplitude_1d)`.

    Supports:
        - `CSI_DATA,<seq>,<mac_or_rx>,...,[i0 r0 i1 r1 ...]`
        - `RX1,<seq>,[i0 r0 ...]`
        - Numeric CSV row of real amplitudes or interleaved I/Q pairs
    Returns None for malformed, empty, or header lines.
    """
    text = line.strip()
    if not text or text.startswith("#") or text.lower().startswith("type,") or text.lower().startswith("seq,"):
        return None

    rx_id: Optional[str] = None
    seq_id: Optional[int] = None

    m = _BRACKET_ARRAY_RE.search(text)
    if m:
        meta_str = text[: m.start()].strip().rstrip(",")
        if meta_str:
            for field in [f.strip() for f in meta_str.split(",") if f.strip() != ""]:
                if _RX_TAG_RE.match(field) or _MAC_RE.match(field):
                    rx_id = field.upper()
                elif seq_id is None and field.isdigit():
                    seq_id = int(field)
        payload = m.group(1)
        tokens = re.split(r"[,\s]+", payload.strip())
    else:
        parts = [p.strip() for p in text.split(",") if p.strip() != ""]
        numeric_parts: List[str] = []
        meta_parts: List[str] = []
        for p in parts:
            try:
                float(p)
                numeric_parts.append(p)
            except ValueError:
                meta_parts.extend(numeric_parts)
                meta_parts.append(p)
                numeric_parts = []
        for field in meta_parts:
            if _RX_TAG_RE.match(field) or _MAC_RE.match(field):
                rx_id = field.upper()
            elif seq_id is None and field.isdigit():
                seq_id = int(field)
        tokens = numeric_parts

    if len(tokens) < 16:
        return None

    try:
        vals = np.asarray([float(t) for t in tokens], dtype=np.float32)
    except ValueError:
        return None

    if not np.all(np.isfinite(vals)):
        return None

    # ESP32 raw CSI payloads typically contain interleaved [imag, real] pairs (length 104, 112, 128, 256)
    if vals.size >= 64 and vals.size % 2 == 0 and np.any(vals < 0):
        imag = vals[0::2]
        real = vals[1::2]
        amp = np.sqrt(real ** 2 + imag ** 2).astype(np.float32)
    else:
        amp = np.abs(vals).astype(np.float32)

    return rx_id, seq_id, amp


def parse_esp32_csi_line(line: str) -> Optional[np.ndarray]:
    """Parse a single ESP32-CSI / ESP-CSI line into a 1D amplitude vector."""
    rec = parse_esp32_packet_record(line)
    return rec[2] if rec is not None else None


def _hampel_clip_1d(arr: np.ndarray, n_sigmas: float = 4.0) -> np.ndarray:
    """Clip ESP32 AGC/packet outlier spikes using median and MAD along time axis."""
    med = np.median(arr, axis=1, keepdims=True)
    mad = np.median(np.abs(arr - med), axis=1, keepdims=True)
    sigma = 1.4826 * mad + 1e-5
    lo = med - n_sigmas * sigma
    hi = med + n_sigmas * sigma
    return np.clip(arr, lo, hi)


def _dwt_denoise_csi(arr: np.ndarray, wavelet: str = "sym4", level: int = 3) -> np.ndarray:
    """Optional sym4 DWT soft-threshold denoising along the time axis for ESP32 CSI."""
    try:
        import pywt
    except ImportError:
        return arr

    C, T, S = arr.shape
    if T < 32:
        return arr

    max_lvl = pywt.dwt_max_level(T, pywt.Wavelet(wavelet).dec_len)
    use_lvl = min(level, max_lvl)
    if use_lvl < 1:
        return arr

    out = np.empty_like(arr)
    for c in range(C):
        coeffs = pywt.wavedec(arr[c], wavelet=wavelet, level=use_lvl, axis=0)
        detail = coeffs[-1]
        sigma = np.median(np.abs(detail)) / 0.6745 + 1e-6
        thresh = sigma * np.sqrt(2.0 * np.log(max(T, 2)))
        denoised_coeffs = [coeffs[0]] + [
            pywt.threshold(d, thresh, mode="soft") for d in coeffs[1:]
        ]
        rec = pywt.waverec(denoised_coeffs, wavelet=wavelet, axis=0)
        out[c] = rec[:T, :]
    return out


class ESP32CSIPreprocessor:
    """
    Exclusive cleaning and preprocessing pipeline for raw ESP32 CSI captures.

    Converts arbitrary ESP32 packet captures (`complex64/128`, interleaved I/Q,
    2D `[T, S]`, 3D `[T, C, S]`/`[C, T, S]`, or 4D `[T, Tx, Rx, S]`) into the
    exact `[C=3, T=3000, S=30]` float32 contract expected by `HARModel`.
    """

    def __init__(
        self,
        target_channels: int = 3,
        target_time: int = 3000,
        target_subcarriers: int = 30,
        apply_dwt: bool = True,
        dwt_wavelet: str = "sym4",
        dwt_level: int = 3,
    ):
        self.target_channels = target_channels
        self.target_time = target_time
        self.target_subcarriers = target_subcarriers
        self.apply_dwt = apply_dwt
        self.dwt_wavelet = dwt_wavelet
        self.dwt_level = dwt_level

    def clean_and_format(self, raw_csi: np.ndarray) -> np.ndarray:
        """Clean and standardize a raw ESP32 CSI array to `[3, 3000, 30]` float32."""
        arr = np.asarray(raw_csi)
        if np.iscomplexobj(arr):
            arr = np.abs(arr)
        arr = arr.astype(np.float32)

        # Replace corrupted NaN/Inf packet entries
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

        # Standardize layout to [C, T, S]
        if arr.ndim == 2:
            # [T, S] single-antenna ESP32 stream -> [1, T, S]
            arr = arr[None, :, :]
        elif arr.ndim == 3:
            # Distinguish [C, T, S] vs [T, C, S]
            if arr.shape[0] <= 9 and arr.shape[1] > 16:
                pass  # already [C, T, S]
            else:
                arr = np.transpose(arr, (1, 0, 2))
        elif arr.ndim == 4:
            T_raw, tx, rx, S_raw = arr.shape
            arr = np.transpose(arr.reshape(T_raw, tx * rx, S_raw), (1, 0, 2))
        else:
            raise ValueError(f"Unsupported ESP32 CSI shape: {arr.shape}")

        C_raw, T_raw, S_raw = arr.shape
        if T_raw < 4 or S_raw < 4:
            raise ValueError(f"ESP32 CSI capture too small: {arr.shape}")

        # Strip null / guard-band / DC zero-variance subcarriers when extra subcarriers exist
        sub_std = np.std(arr, axis=(0, 1))
        active_subs = sub_std > 1e-6
        if int(active_subs.sum()) >= max(16, self.target_subcarriers // 2) and int(active_subs.sum()) < S_raw:
            arr = arr[:, :, active_subs]
            S_raw = arr.shape[2]

        # Hampel outlier clipping for ESP32 AGC spikes
        arr = _hampel_clip_1d(arr, n_sigmas=4.0)

        # Optional sym4 wavelet denoising along time
        if self.apply_dwt:
            arr = _dwt_denoise_csi(arr, wavelet=self.dwt_wavelet, level=self.dwt_level)

        # Align channels to target_channels=3 (tile 1- or 2-antenna ESP32 streams)
        if C_raw > self.target_channels:
            arr = arr[: self.target_channels]
        elif C_raw < self.target_channels:
            reps = (self.target_channels + C_raw - 1) // C_raw
            arr = np.tile(arr, (reps, 1, 1))[: self.target_channels]

        # Fast vectorized bilinear resampling of (T_raw, S_raw) -> (target_time, target_subcarriers)
        if T_raw != self.target_time or S_raw != self.target_subcarriers:
            ten = torch.from_numpy(arr).unsqueeze(0)  # [1, C, T_raw, S_raw]
            ten = F.interpolate(
                ten,
                size=(self.target_time, self.target_subcarriers),
                mode="bilinear",
                align_corners=False,
            )
            arr = ten.squeeze(0).numpy()

        # Per-sample zero-mean, unit-variance Z-score normalization
        mean = np.mean(arr, axis=(1, 2), keepdims=True)
        std = np.std(arr, axis=(1, 2), keepdims=True)
        arr = (arr - mean) / (std + 1e-5)
        return np.ascontiguousarray(arr, dtype=np.float32)


def load_esp32_capture_windows(
    source_path: Optional[Path],
    preprocessor: ESP32CSIPreprocessor,
    window_packets: int = 300,
    stride_packets: int = 150,
    max_windows: int = 32,
) -> List[np.ndarray]:
    """Load and segment `.csv`, `.txt`, or `.npy` ESP32 captures into cleaned `[3, 3000, 30]` windows."""
    if source_path is None or not source_path.exists():
        raise FileNotFoundError(f"ESP32 capture path not found: {source_path}")

    files: List[Path]
    if source_path.is_dir():
        files = sorted(
            list(source_path.glob("*.csv"))
            + list(source_path.glob("*.txt"))
            + list(source_path.glob("*.npy"))
        )
    else:
        files = [source_path]

    if not files:
        raise FileNotFoundError(f"No .csv/.txt/.npy ESP32 CSI files found in {source_path}")

    windows: List[np.ndarray] = []
    for fpath in files:
        if fpath.suffix.lower() == ".npy":
            arr = np.load(str(fpath))
            # If stacked windows [N, C, T, S], unpack individually
            if arr.ndim == 4 and arr.shape[0] <= 200 and arr.shape[1] in (1, 2, 3):
                for i in range(arr.shape[0]):
                    windows.append(preprocessor.clean_and_format(arr[i]))
                    if len(windows) >= max_windows:
                        return windows
            else:
                windows.append(preprocessor.clean_and_format(arr))
        else:
            parsed_rows: List[np.ndarray] = []
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    pkt = parse_esp32_csi_line(line)
                    if pkt is not None:
                        parsed_rows.append(pkt)
            if not parsed_rows:
                continue
            min_len = min(r.size for r in parsed_rows)
            seq = np.stack([r[:min_len] for r in parsed_rows], axis=0)  # [T_pkts, S]
            if seq.shape[0] <= window_packets:
                windows.append(preprocessor.clean_and_format(seq))
            else:
                for start in range(0, seq.shape[0] - window_packets + 1, stride_packets):
                    windows.append(preprocessor.clean_and_format(seq[start : start + window_packets]))
                    if len(windows) >= max_windows:
                        return windows
        if len(windows) >= max_windows:
            break

    if not windows:
        raise ValueError(f"No valid ESP32 CSI packets could be parsed from {source_path}")
    return windows


def simulate_esp32_windows(
    preprocessor: ESP32CSIPreprocessor,
    num_windows: int = 16,
    seed: int = 42,
) -> List[np.ndarray]:
    """Generate realistic simulated ESP32 1-antenna 52-subcarrier complex CSI windows."""
    rng = np.random.default_rng(seed)
    windows: List[np.ndarray] = []
    t_axis = np.linspace(0.0, 3.0, 300, dtype=np.float32)[:, None]  # ~100 Hz ESP32 capture
    s_axis = np.linspace(0.0, np.pi, 52, dtype=np.float32)[None, :]

    for w in range(num_windows):
        n_active = w % 4  # 0..3 synthetic users
        base_amp = 18.0 + 3.0 * np.sin(s_axis * 2.0)
        dyn = np.zeros((300, 52), dtype=np.float32)
        for u in range(n_active):
            freq = 1.2 + 0.9 * u + 0.2 * rng.random()
            burst_center = 0.6 + 0.7 * u
            env = np.exp(-((t_axis - burst_center) ** 2) / 0.18)
            dyn += (4.0 + u) * env * np.sin(2.0 * np.pi * freq * t_axis + s_axis * (u + 1))

        noise = rng.normal(0.0, 0.35, size=(300, 52)).astype(np.float32)
        # Inject occasional ESP32 AGC spike + null guard bands to exercise cleaning
        raw_amp = base_amp + dyn + noise
        raw_amp[:, :2] = 0.0
        raw_amp[:, -2:] = 0.0
        raw_amp[w % 300, 10] += 80.0
        phase = rng.uniform(-np.pi, np.pi, size=(300, 52)).astype(np.float32)
        complex_csi = raw_amp * np.exp(1j * phase)
        windows.append(preprocessor.clean_and_format(complex_csi))

    return windows


class ESP32TargetDataset(Dataset):
    """Target-domain PyTorch Dataset wrapping cleaned `[3, 3000, 30]` ESP32 CSI windows."""

    def __init__(self, windows: Sequence[np.ndarray]):
        self.windows = [np.ascontiguousarray(w, dtype=np.float32) for w in windows]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor]:
        return (torch.from_numpy(self.windows[idx]),)


# =============================================================================
# 3. Live ESP32 Stream Readers (UDP & Optional Serial)
# =============================================================================

class ESP32StreamReader:
    """
    Background packet collector for UDP or Serial ESP32 CSI streams.

    Supports both single-receiver `[T, S]` streams (`num_receivers=1`) and
    3-ESP32 (`RX1, RX2, RX3`) sequence-aligned `[3, T, S]` streams (`num_receivers=3`).
    """

    def __init__(
        self,
        mode: str,
        preprocessor: ESP32CSIPreprocessor,
        udp_port: int = 5500,
        serial_port: str = "COM3",
        baudrate: int = 921600,
        window_packets: int = 300,
        num_receivers: int = 1,
    ):
        self.mode = mode
        self.preprocessor = preprocessor
        self.udp_port = udp_port
        self.serial_port = serial_port
        self.baudrate = baudrate
        self.window_packets = window_packets
        self.num_receivers = max(1, int(num_receivers))
        self._stop_event = threading.Event()
        self._window_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=16)
        self._thread: Optional[threading.Thread] = None

        # State for single-receiver and sequence-aligned multi-receiver buffering
        self._single_buf: List[np.ndarray] = []
        self._rx_map: Dict[str, int] = {}
        self._seq_buckets: Dict[int, Dict[int, np.ndarray]] = {}
        self._next_seq_fallback: int = 0

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)

    def get_window(self, timeout: float = 0.2) -> Optional[np.ndarray]:
        try:
            return self._window_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _enqueue_cleaned(self, cleaned: np.ndarray) -> None:
        if self._window_queue.full():
            try:
                self._window_queue.get_nowait()
            except queue.Empty:
                pass
        self._window_queue.put_nowait(cleaned)

    def _push_packets(self, buf: List[np.ndarray]) -> None:
        min_len = min(r.size for r in buf)
        seq = np.stack([r[:min_len] for r in buf], axis=0)
        self._enqueue_cleaned(self.preprocessor.clean_and_format(seq))

    def ingest_line(self, line: str) -> Optional[np.ndarray]:
        """Parse one packet line and emit a cleaned `[3, 3000, 30]` window when ready."""
        rec = parse_esp32_packet_record(line)
        if rec is None:
            return None
        rx_id, seq_id, amp = rec

        if self.num_receivers == 1:
            self._single_buf.append(amp)
            if len(self._single_buf) >= self.window_packets:
                min_len = min(r.size for r in self._single_buf)
                seq = np.stack([r[:min_len] for r in self._single_buf], axis=0)
                cleaned = self.preprocessor.clean_and_format(seq)
                self._single_buf = self._single_buf[self.window_packets // 2 :]
                self._enqueue_cleaned(cleaned)
                return cleaned
            return None

        # Multi-receiver (e.g., 3-ESP32 RX1/RX2/RX3) sequence-aligned assembly
        rx_key = rx_id or "RX0"
        if rx_key not in self._rx_map:
            if len(self._rx_map) >= self.num_receivers:
                return None
            self._rx_map[rx_key] = len(self._rx_map)
        rx_idx = self._rx_map[rx_key]

        if seq_id is None:
            seq_id = self._next_seq_fallback
            if rx_idx == self.num_receivers - 1:
                self._next_seq_fallback += 1

        bucket = self._seq_buckets.setdefault(seq_id, {})
        bucket[rx_idx] = amp

        complete_seqs = sorted(s for s, b in self._seq_buckets.items() if len(b) >= self.num_receivers)
        if len(complete_seqs) >= self.window_packets:
            use_seqs = complete_seqs[: self.window_packets]
            min_len = min(
                self._seq_buckets[s][r].size
                for s in use_seqs
                for r in range(self.num_receivers)
            )
            # Build [num_receivers, window_packets, S] tensor before cleaning
            aligned = np.stack(
                [
                    np.stack([self._seq_buckets[s][r][:min_len] for s in use_seqs], axis=0)
                    for r in range(self.num_receivers)
                ],
                axis=0,
            )
            cleaned = self.preprocessor.clean_and_format(aligned)
            cutoff = use_seqs[self.window_packets // 2 - 1]
            self._seq_buckets = {s: b for s, b in self._seq_buckets.items() if s > cutoff}
            self._enqueue_cleaned(cleaned)
            return cleaned
        return None

    def _run_loop(self) -> None:
        if self.mode == "udp":
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(0.5)
            sock.bind(("0.0.0.0", self.udp_port))
            try:
                while not self._stop_event.is_set():
                    try:
                        data, _ = sock.recvfrom(8192)
                    except socket.timeout:
                        continue
                    for line in data.decode("utf-8", errors="ignore").splitlines():
                        self.ingest_line(line)
            finally:
                sock.close()
        elif self.mode == "serial":
            try:
                import serial
            except ImportError as exc:
                raise RuntimeError(
                    "pyserial is required for `--source serial`. Install via `pip install pyserial`."
                ) from exc
            with serial.Serial(self.serial_port, self.baudrate, timeout=0.5) as ser:
                while not self._stop_event.is_set():
                    raw = ser.readline()
                    if not raw:
                        continue
                    self.ingest_line(raw.decode("utf-8", errors="ignore"))


# =============================================================================
# 4. Adaptation & Inference Helpers
# =============================================================================

def adapt_model_to_esp32(
    model: HARModel,
    windows: Sequence[np.ndarray],
    config: Dict[str, Any],
    epochs: int = 5,
    save_adapted_path: Optional[Path] = None,
    verbose: bool = True,
) -> Tuple[HARModel, Dict[str, List[float]], bool]:
    """Adapt `.pkl` source HARModel on cleaned ESP32 windows via CAPAFiAdaptationEngine."""
    ds = ESP32TargetDataset(windows)
    batch_size = min(int(config.get("batch_size", 16)), max(1, len(ds)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)

    trainer = CAPAFiAdaptationEngine(model=model, config=config)
    state_before = {
        name: p.clone().detach().cpu() for name, p in model.slot_head.named_parameters()
    }
    history = trainer.adapt(
        target_loader=loader,
        epochs=epochs,
        save_path=str(save_adapted_path) if save_adapted_path else None,
        verbose=verbose,
    )
    is_frozen = trainer.verify_classifier_frozen(state_before)
    model.eval()
    return model, history, is_frozen


@torch.no_grad()
def predict_esp32_window(
    model: HARModel,
    window: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Run single-window multi-user inference and return slot predictions + occupancy."""
    model.eval()
    x = torch.from_numpy(window).unsqueeze(0).to(device)  # [1, 3, 3000, 30]
    logits, _ = model(x)
    probs = F.softmax(logits, dim=-1)[0].cpu().numpy()  # [M, 7]
    pred_classes = np.argmax(probs, axis=-1)             # [M]
    slot_confs = probs[np.arange(len(pred_classes)), pred_classes]
    active_slots = [
        (i + 1, CLASS_NAMES[int(cls)], float(slot_confs[i]))
        for i, cls in enumerate(pred_classes)
        if int(cls) != 0
    ]
    return {
        "occupancy": len(active_slots),
        "pred_classes": pred_classes,
        "probs": probs,
        "slot_confs": slot_confs,
        "active_slots": active_slots,
    }


# =============================================================================
# 5. Interactive Desktop UI (Tkinter + Matplotlib)
# =============================================================================

def launch_esp32_ui(
    initial_pkl: Path,
    config: Dict[str, Any],
    initial_source: str = "simulate",
    initial_input_path: Optional[Path] = None,
    initial_epochs: int = 5,
    udp_port: int = 5500,
    serial_port: str = "COM3",
    num_receivers: int = 1,
) -> None:
    """Launch the interactive CAPA-Fi ESP32 adaptation and live inference UI."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    root = tk.Tk()
    root.title("CAPA-Fi | ESP32 Live Target Adaptation & Multi-User Demo")
    root.geometry("1180x780")

    preprocessor = ESP32CSIPreprocessor(
        target_channels=config["channels"],
        target_time=config["time_steps"],
        target_subcarriers=config["subcarriers"],
    )
    device = torch.device(config.get("device", "cpu"))

    state: Dict[str, Any] = {
        "model": None,
        "windows": [],
        "history": None,
        "cursor": 0,
        "live_running": False,
        "stream_reader": None,
    }

    # --- Top control panel ---
    ctrl = ttk.LabelFrame(root, text="Pipeline Configuration", padding=8)
    ctrl.pack(fill=tk.X, padx=10, pady=6)

    pkl_var = tk.StringVar(value=str(initial_pkl))
    src_var = tk.StringVar(value=initial_source)
    path_var = tk.StringVar(value=str(initial_input_path or ""))
    epochs_var = tk.IntVar(value=initial_epochs)
    port_var = tk.StringVar(value=serial_port if initial_source == "serial" else str(udp_port))
    rx_var = tk.IntVar(value=num_receivers)

    ttk.Label(ctrl, text="Source Model (.pkl):").grid(row=0, column=0, sticky="w", padx=4)
    ttk.Entry(ctrl, textvariable=pkl_var, width=42).grid(row=0, column=1, padx=4)
    ttk.Button(
        ctrl,
        text="Browse...",
        command=lambda: pkl_var.set(filedialog.askopenfilename(filetypes=[("Pickle", "*.pkl"), ("All", "*.*")]) or pkl_var.get()),
    ).grid(row=0, column=2, padx=4)

    ttk.Label(ctrl, text="ESP32 Source:").grid(row=0, column=3, sticky="w", padx=6)
    ttk.Combobox(ctrl, textvariable=src_var, values=["simulate", "file", "udp", "serial"], width=10, state="readonly").grid(row=0, column=4, padx=4)

    ttk.Label(ctrl, text="Capture File/Dir:").grid(row=1, column=0, sticky="w", padx=4, pady=4)
    ttk.Entry(ctrl, textvariable=path_var, width=42).grid(row=1, column=1, padx=4, pady=4)
    ttk.Button(
        ctrl,
        text="Browse...",
        command=lambda: path_var.set(filedialog.askopenfilename(filetypes=[("ESP32 CSI", "*.csv *.txt *.npy"), ("All", "*.*")]) or path_var.get()),
    ).grid(row=1, column=2, padx=4, pady=4)

    ttk.Label(ctrl, text="Epochs:").grid(row=1, column=3, sticky="w", padx=6)
    ttk.Spinbox(ctrl, from_=1, to=50, textvariable=epochs_var, width=6).grid(row=1, column=4, sticky="w", padx=4)
    ttk.Label(ctrl, text="Port/COM:").grid(row=1, column=5, sticky="w", padx=4)
    ttk.Entry(ctrl, textvariable=port_var, width=10).grid(row=1, column=6, padx=4)
    ttk.Label(ctrl, text="RX Boards:").grid(row=0, column=5, sticky="w", padx=4)
    ttk.Spinbox(ctrl, from_=1, to=3, textvariable=rx_var, width=5).grid(row=0, column=6, sticky="w", padx=4)

    # --- Action buttons & summary banner ---
    actions = ttk.Frame(root, padding=6)
    actions.pack(fill=tk.X, padx=10)

    status_var = tk.StringVar(value="Status: Ready. Load `.pkl` model and run ESP32 adaptation.")
    occ_var = tk.StringVar(value="Estimated Occupancy: -- / 6")
    slots_var = tk.StringVar(value="Detected Activities: --")

    def append_log(msg: str) -> None:
        log_text.configure(state="normal")
        log_text.insert(tk.END, msg + "\n")
        log_text.see(tk.END)
        log_text.configure(state="disabled")

    def draw_window_result(win: np.ndarray, res: Dict[str, Any]) -> None:
        occ_var.set(f"Estimated Occupancy: {res['occupancy']} / {config['num_slots']} active users")
        if res["active_slots"]:
            slot_str = "  |  ".join(f"Slot {s}: {name} ({conf*100:.1f}%)" for s, name, conf in res["active_slots"])
        else:
            slot_str = "Room Empty (All slots NO_PERSON)"
        slots_var.set(f"Detected Activities: {slot_str}")

        ax_csi.clear()
        ax_csi.imshow(win[0, ::10, :].T, aspect="auto", origin="lower", cmap="viridis")
        ax_csi.set_title("Cleaned ESP32 CSI Amplitude (Ch 0, 30 Subcarriers)")
        ax_csi.set_xlabel("Time Frame (downsampled)")
        ax_csi.set_ylabel("Subcarrier Index")

        ax_prob.clear()
        mean_probs = res["probs"].mean(axis=0)
        colors = ["#6c757d" if i == 0 else "#1f77b4" for i in range(len(CLASS_NAMES))]
        ax_prob.bar(CLASS_NAMES, mean_probs, color=colors)
        ax_prob.set_ylim(0.0, 1.0)
        ax_prob.set_title("Mean Slot Class Probabilities")
        ax_prob.tick_params(axis="x", rotation=25)

        ax_loss.clear()
        hist = state.get("history")
        if hist and hist.get("epoch"):
            ax_loss.plot(hist["epoch"], hist["loss_total"], marker="o", label="Total Loss")
            ax_loss.plot(hist["epoch"], hist["mean_confidence"], marker="s", label="Mean Conf")
            ax_loss.set_title("ESP32 Target Adaptation Curve")
            ax_loss.set_xlabel("Epoch")
            ax_loss.legend(loc="best", fontsize=8)
        else:
            ax_loss.set_title("ESP32 Target Adaptation Curve (pending)")

        fig.tight_layout()
        canvas.draw()

    def collect_windows_from_ui() -> List[np.ndarray]:
        src = src_var.get()
        if src == "simulate":
            return simulate_esp32_windows(preprocessor, num_windows=12)
        if src == "file":
            p = Path(path_var.get().strip())
            return load_esp32_capture_windows(p, preprocessor, max_windows=32)
        # UDP or Serial capture burst of 4 windows
        reader = ESP32StreamReader(
            mode=src,
            preprocessor=preprocessor,
            udp_port=int(port_var.get()) if src == "udp" else udp_port,
            serial_port=port_var.get() if src == "serial" else serial_port,
            num_receivers=int(rx_var.get()),
        )
        reader.start()
        captured: List[np.ndarray] = []
        deadline = time.time() + 10.0
        while len(captured) < 4 and time.time() < deadline:
            w = reader.get_window(timeout=0.3)
            if w is not None:
                captured.append(w)
        reader.stop()
        if not captured:
            raise RuntimeError(f"No ESP32 packets received over {src} within 10s.")
        return captured

    def on_adapt_click() -> None:
        status_var.set("Status: Loading `.pkl` model & adapting on cleaned ESP32 data...")
        adapt_btn.configure(state="disabled")

        def worker() -> None:
            try:
                model = load_source_model_pkl(Path(pkl_var.get().strip()), config)
                wins = collect_windows_from_ui()
                adapted_model, hist, frozen = adapt_model_to_esp32(
                    model=model,
                    windows=wins,
                    config=config,
                    epochs=int(epochs_var.get()),
                    save_adapted_path=PROJECT_ROOT / "checkpoints" / "esp32_adapted_model.pt",
                    verbose=False,
                )
                state["model"] = adapted_model
                state["windows"] = wins
                state["history"] = hist
                state["cursor"] = 0
                res = predict_esp32_window(adapted_model, wins[0], device)

                def finish() -> None:
                    adapt_btn.configure(state="normal")
                    status_var.set(
                        f"Status: Adapted ({len(wins)} windows, classifier_frozen={frozen})."
                    )
                    append_log(
                        f"[Adapt Done] windows={len(wins)}, final_loss={hist['loss_total'][-1]:.4f}, "
                        f"mean_conf={hist['mean_confidence'][-1]:.3f}, frozen={frozen}"
                    )
                    draw_window_result(wins[0], res)

                root.after(0, finish)
            except Exception as exc:
                root.after(0, lambda: (adapt_btn.configure(state="normal"), status_var.set("Status: Error"), messagebox.showerror("ESP32 Adaptation Error", str(exc))))

        threading.Thread(target=worker, daemon=True).start()

    def on_next_window() -> None:
        if state["model"] is None:
            try:
                state["model"] = load_source_model_pkl(Path(pkl_var.get().strip()), config).to(device)
            except Exception as exc:
                messagebox.showerror("Model Load Error", str(exc))
                return
        if not state["windows"]:
            try:
                state["windows"] = collect_windows_from_ui()
            except Exception as exc:
                messagebox.showerror("ESP32 Data Error", str(exc))
                return
        idx = state["cursor"] % len(state["windows"])
        state["cursor"] += 1
        win = state["windows"][idx]
        res = predict_esp32_window(state["model"], win, device)
        draw_window_result(win, res)
        append_log(f"[Window {idx+1}/{len(state['windows'])}] Occupancy={res['occupancy']} | {res['active_slots']}")

    def live_tick() -> None:
        if not state["live_running"]:
            return
        reader = state.get("stream_reader")
        if reader is not None:
            win = reader.get_window(timeout=0.05)
            if win is not None and state["model"] is not None:
                res = predict_esp32_window(state["model"], win, device)
                draw_window_result(win, res)
        else:
            on_next_window()
        root.after(1200, live_tick)

    def on_toggle_live() -> None:
        if state["live_running"]:
            state["live_running"] = False
            if state["stream_reader"] is not None:
                state["stream_reader"].stop()
                state["stream_reader"] = None
            live_btn.configure(text="Start Live Demo")
            status_var.set("Status: Live demo paused.")
        else:
            if state["model"] is None:
                try:
                    state["model"] = load_source_model_pkl(Path(pkl_var.get().strip()), config).to(device)
                except Exception as exc:
                    messagebox.showerror("Model Load Error", str(exc))
                    return
            src = src_var.get()
            if src in ("udp", "serial"):
                reader = ESP32StreamReader(
                    mode=src,
                    preprocessor=preprocessor,
                    udp_port=int(port_var.get()) if src == "udp" else udp_port,
                    serial_port=port_var.get() if src == "serial" else serial_port,
                    num_receivers=int(rx_var.get()),
                )
                reader.start()
                state["stream_reader"] = reader
            state["live_running"] = True
            live_btn.configure(text="Stop Live Demo")
            status_var.set(f"Status: Live ESP32 inference running ({src})...")
            live_tick()

    adapt_btn = ttk.Button(actions, text="1. Clean ESP32 Data & Adapt Model", command=on_adapt_click)
    adapt_btn.pack(side=tk.LEFT, padx=4)
    ttk.Button(actions, text="2. Predict Next Window", command=on_next_window).pack(side=tk.LEFT, padx=4)
    live_btn = ttk.Button(actions, text="3. Start Live Demo", command=on_toggle_live)
    live_btn.pack(side=tk.LEFT, padx=4)

    banner = ttk.LabelFrame(root, text="Live Multi-User Prediction", padding=8)
    banner.pack(fill=tk.X, padx=10, pady=4)
    ttk.Label(banner, textvariable=occ_var, font=("Segoe UI", 12, "bold")).pack(anchor="w")
    ttk.Label(banner, textvariable=slots_var, font=("Segoe UI", 10)).pack(anchor="w")
    ttk.Label(banner, textvariable=status_var).pack(anchor="w")

    # --- Embedded Matplotlib Canvas ---
    fig = Figure(figsize=(11, 4.2), dpi=100)
    ax_csi = fig.add_subplot(1, 3, 1)
    ax_prob = fig.add_subplot(1, 3, 2)
    ax_loss = fig.add_subplot(1, 3, 3)
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=4)

    log_text = tk.Text(root, height=6, state="disabled")
    log_text.pack(fill=tk.X, padx=10, pady=(0, 8))

    root.mainloop()


# =============================================================================
# 6. CLI Entry Point
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="CAPA-Fi ESP32 Live Demo Pipeline & UI")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    parser.add_argument("--source-pkl", type=str, default=str(PROJECT_ROOT / "checkpoints" / "source_model.pkl"))
    parser.add_argument("--export-pkl", type=str, default=None, help="Export a .pt checkpoint to .pkl and exit")
    parser.add_argument("--from-pt", type=str, default=str(PROJECT_ROOT / "checkpoints" / "source_model.pt"))
    parser.add_argument("--source", choices=["simulate", "file", "udp", "serial"], default="simulate")
    parser.add_argument("--input-path", type=str, default=None, help="Captured ESP32 .csv/.txt/.npy file or directory")
    parser.add_argument("--udp-port", type=int, default=5500)
    parser.add_argument("--serial-port", type=str, default="COM3")
    parser.add_argument("--num-rx", type=int, default=1, help="Number of ESP32 receivers (1 or 3 for RX1/RX2/RX3)")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--no-ui", action="store_true", help="Run headless CLI adaptation + inference without launching Tkinter UI")
    args = parser.parse_args()

    if args.export_pkl:
        out = export_checkpoint_to_pkl(Path(args.from_pt), Path(args.export_pkl))
        print(f"[ESP32 Demo] Exported {args.from_pt} -> {out} ({out.stat().st_size / (1024 * 1024):.2f} MB)")
        return

    config = load_adaptation_config(Path(args.config))

    if not args.no_ui:
        launch_esp32_ui(
            initial_pkl=Path(args.source_pkl),
            config=config,
            initial_source=args.source,
            initial_input_path=Path(args.input_path) if args.input_path else None,
            initial_epochs=args.epochs,
            udp_port=args.udp_port,
            serial_port=args.serial_port,
            num_receivers=args.num_rx,
        )
        return

    # Headless CLI pipeline execution
    preprocessor = ESP32CSIPreprocessor(
        target_channels=config["channels"],
        target_time=config["time_steps"],
        target_subcarriers=config["subcarriers"],
    )
    model = load_source_model_pkl(Path(args.source_pkl), config)
    if args.source == "file":
        windows = load_esp32_capture_windows(Path(args.input_path), preprocessor)
    elif args.source == "simulate":
        windows = simulate_esp32_windows(preprocessor, num_windows=8)
    else:
        reader = ESP32StreamReader(
            mode=args.source,
            preprocessor=preprocessor,
            udp_port=args.udp_port,
            serial_port=args.serial_port,
            num_receivers=args.num_rx,
        )
        reader.start()
        windows = []
        deadline = time.time() + 15.0
        while len(windows) < 4 and time.time() < deadline:
            w = reader.get_window(timeout=0.3)
            if w is not None:
                windows.append(w)
        reader.stop()
        if not windows:
            raise RuntimeError(f"No ESP32 packets received on {args.source} within 15s.")

    adapted_model, history, is_frozen = adapt_model_to_esp32(
        model=model,
        windows=windows,
        config=config,
        epochs=args.epochs,
        save_adapted_path=PROJECT_ROOT / "checkpoints" / "esp32_adapted_model.pt",
        verbose=True,
    )
    assert is_frozen, "Classifier head weights changed during ESP32 adaptation!"

    device = torch.device(config.get("device", "cpu"))
    res = predict_esp32_window(adapted_model.to(device), windows[0], device)
    print(f"[ESP32 Inference Sample 0] Occupancy: {res['occupancy']} / {config['num_slots']} | Active Slots: {res['active_slots']}")


if __name__ == "__main__":
    main()
