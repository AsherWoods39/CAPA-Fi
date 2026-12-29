"""
CAPA-Fi: Target Adaptation Engine Runner & Verification Pipeline

Executes:
1. Ingestion of configs/default_config.yaml (with CLI overrides for protocol & data path)
2. Ingestion of source model checkpoint (checkpoints/source_model.pt)
3. Session-grouped target_adapt split (70%) filtered strictly to the target protocol
   (target labels are ONLY used offline to simulate partial-set availability; never passed to loss/optimizer)
4. Multi-epoch adaptation loop using CAPAFiAdaptationEngine
5. Verification of frozen classifier bitwise invariant & backbone weight delta
6. Protocol-specific checkpoint & telemetry persistence with run provenance metadata
"""

import argparse
import os
import random
import sys
from pathlib import Path
from typing import Set

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptation.trainer import CAPAFiAdaptationEngine, TargetAdaptationTrainer  # noqa: E402,F401
from src.dataset import (  # noqa: E402
    MultiUserCSIDatasetWithPreprocessing,
    _extract_session_id,
    _has_npy_files,
    build_wimans_target_df,
    extract_target_slots,
    split_by_session,
)
from src.models.har_model import HARModel  # noqa: E402


def _resolve_path(path_val) -> Path:
    p = Path(path_val)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_protocol_allowed_classes(protocol: str, config: dict) -> Set[int]:
    proto = str(protocol).strip().lower()
    if proto == "closed_set":
        return {int(c) for c in config.get("source_classes", [1, 2, 3, 4, 5, 6])}
    if proto == "partial_75":
        return {int(c) for c in config.get("target_classes_partial_75", [1, 2, 3, 4])}
    if proto == "partial_50":
        return {int(c) for c in config.get("target_classes_partial_50", [1, 2, 3])}
    raise ValueError(f"Unsupported protocol '{protocol}'. Choose from: closed_set, partial_75, partial_50.")


def filter_df_by_protocol(df, allowed_classes: Set[int], num_slots: int = 6):
    """Keep rows whose active user classes are a subset of allowed_classes (empty/NO_PERSON rows kept)."""
    keep_mask = []
    for _, row in df.iterrows():
        slots = extract_target_slots(row, num_slots=num_slots).tolist()
        active = {c for c in slots if c > 0}
        keep_mask.append(active.issubset(allowed_classes))
    return df.loc[keep_mask].reset_index(drop=True)


def load_full_config(config_path: Path) -> dict:
    """Loads configuration and merges model, data, system, and adaptation sections."""
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file missing at {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    adapt_cfg = cfg.get("adaptation", {})
    model_cfg = cfg.get("model", {})
    system_cfg = cfg.get("system", {})
    data_cfg = cfg.get("data", {})

    merged = dict(adapt_cfg)
    raw_device = str(system_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    if raw_device.startswith("cuda") and not torch.cuda.is_available():
        raw_device = "cpu"
    merged["device"] = raw_device
    merged["seed"] = int(system_cfg.get("seed", 42))
    merged["num_classes"] = int(model_cfg.get("num_activity_classes_K", 6))
    merged["total_classes"] = int(model_cfg.get("total_classes", 7))
    merged["num_slots"] = int(model_cfg.get("max_users_M", 6))
    merged["latent_dim"] = int(model_cfg.get("latent_dim_D", 256))
    merged["channels"] = int(data_cfg.get("channels_C", 3))
    merged["time_steps"] = int(data_cfg.get("window_size_T", 3000))
    merged["subcarriers"] = int(data_cfg.get("subcarriers_S", 30))
    merged["raw_data_dir"] = data_cfg.get("raw_data_dir", "data/raw/WiMANS")
    merged["processed_dir"] = data_cfg.get("processed_dir", "data/processed/WiMANS")
    merged["protocol"] = data_cfg.get("protocol", "partial_75")
    merged["source_classes"] = data_cfg.get("source_classes", [1, 2, 3, 4, 5, 6])
    merged["target_classes_partial_75"] = data_cfg.get("target_classes_partial_75", [1, 2, 3, 4])
    merged["target_classes_partial_50"] = data_cfg.get("target_classes_partial_50", [1, 2, 3])
    default_workers = min(2, os.cpu_count() or 0) if torch.cuda.is_available() else 0
    merged["num_workers"] = (
        int(system_cfg["num_workers"])
        if system_cfg.get("num_workers") is not None
        else default_workers
    )
    merged["target_env"] = adapt_cfg.get("target_env", "meeting_room")
    merged["target_band"] = adapt_cfg.get("target_band", "2.4GHz")
    merged["raw_config"] = cfg
    return merged


def get_target_dataloader(config: dict, allow_synthetic: bool = True) -> DataLoader:
    """
    Loads the 70% session-grouped target_adapt split from WiMANS annotation.csv,
    holding out 30% target_test sessions, then filters target_adapt to the active protocol's
    allowed classes so partial-set adaptation actually observes a partial target domain.
    """
    if config.get("raw_data_dir_override"):
        chosen_dir = _resolve_path(config["raw_data_dir_override"])
    else:
        raw_dir = _resolve_path(config.get("raw_data_dir", "data/raw/WiMANS"))
        proc_dir = _resolve_path(config.get("processed_dir", "data/processed/WiMANS"))
        chosen_dir = proc_dir if _has_npy_files(proc_dir) else raw_dir

    protocol = str(config.get("protocol", "closed_set")).strip().lower()
    allowed = get_protocol_allowed_classes(protocol, config)

    if _has_npy_files(chosen_dir):
        try:
            filtered_df = build_wimans_target_df(
                raw_data_dir=chosen_dir,
                target_env=config.get("target_env", "meeting_room"),
                target_band=config.get("target_band", "2.4GHz"),
                num_slots=config["num_slots"],
            )
            adapt_full_df, test_full_df = split_by_session(
                filtered_df, val_ratio=0.30, seed=int(config.get("seed", 42))
            )
            adapt_sessions = set(adapt_full_df["label"].astype(str).map(_extract_session_id))
            test_sessions = set(test_full_df["label"].astype(str).map(_extract_session_id))
            overlap = adapt_sessions & test_sessions
            assert len(overlap) == 0, f"Session leakage detected between target_adapt and target_test: {overlap}"

            adapt_df = filter_df_by_protocol(adapt_full_df, allowed, num_slots=config["num_slots"])
            test_proto_df = filter_df_by_protocol(test_full_df, allowed, num_slots=config["num_slots"])
            if len(adapt_df) == 0:
                raise ValueError(f"Zero target_adapt samples remain for protocol={protocol}, allowed={sorted(allowed)}")

            adapt_proto_sessions = adapt_df["label"].astype(str).map(_extract_session_id).nunique()
            print(
                f"[Data Engine] WiMANS target domain (env={config.get('target_env')}, band={config.get('target_band')}, "
                f"protocol={protocol}, allowed={sorted(allowed)}): "
                f"valid={len(filtered_df)} | adapt_full={len(adapt_full_df)} -> adapt_protocol={len(adapt_df)} "
                f"({adapt_proto_sessions} sessions) | test_full={len(test_full_df)} -> test_protocol={len(test_proto_df)} "
                f"({len(test_sessions)} sessions) | session_overlap={len(overlap)}"
            )

            num_workers = int(config.get("num_workers", 0))
            is_kaggle = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or os.path.exists("/kaggle")
            ds = MultiUserCSIDatasetWithPreprocessing(
                data_dir=str(chosen_dir),
                annotations_df=adapt_df,
                fixed_length=config["time_steps"],
                num_slots=config["num_slots"],
                in_channels=config["channels"],
                subcarriers=config["subcarriers"],
                disk_cache_dir="/tmp/capa_fi_cache" if is_kaggle else None,
                max_ram_cache_mb=0 if num_workers > 0 else 1024,
                auto_download=False,
                strict=True,
            )
            loader = DataLoader(
                ds,
                batch_size=int(config.get("batch_size", 32)),
                shuffle=True,
                num_workers=num_workers,
                pin_memory=torch.cuda.is_available(),
                persistent_workers=(num_workers > 0),
            )
            print(f"[Data Engine] Loaded real target_adapt DataLoader ({len(ds)} samples from {chosen_dir})")
            return loader
        except Exception as e:
            if not allow_synthetic:
                raise
            print(f"[Data Engine] Real dataset fallback triggered ({e}). Using synthetic target CSI streaming.")
    else:
        if not allow_synthetic:
            raise FileNotFoundError(
                f"No .npy files found under {chosen_dir}. Pass --raw_data_dir pointing to WiMANS "
                f"(or --allow_synthetic for dry-run debugging)."
            )
        print(f"[Data Engine] No .npy files found in {chosen_dir}. Using synthetic target CSI streaming.")

    B_total = 64
    C, T, S = config["channels"], config["time_steps"], config["subcarriers"]
    x_synthetic = torch.randn(B_total, C, T, S, dtype=torch.float32)
    loader = DataLoader(TensorDataset(x_synthetic), batch_size=int(config.get("batch_size", 32)), shuffle=True)
    print(f"[Data Engine] Synthesized target CSI DataLoader: {B_total} samples (Shape: {list(x_synthetic.shape[1:])})")
    return loader


def load_or_create_model(
    config: dict,
    source_checkpoint: str = None,
    strict_checkpoint: bool = False,
) -> torch.nn.Module:
    """Loads HARModel from source_checkpoint (raises if missing when strict_checkpoint=True)."""
    checkpoint_path = (
        _resolve_path(source_checkpoint)
        if source_checkpoint
        else (PROJECT_ROOT / "checkpoints" / "source_model.pt")
    )
    raw_cfg = config.get("raw_config")
    if raw_cfg is not None:
        model = HARModel.from_config(raw_cfg)
    else:
        model = HARModel(
            in_channels=config["channels"],
            latent_dim=config["latent_dim"],
            num_slots=config["num_slots"],
            total_classes=config["total_classes"],
        )

    if checkpoint_path.exists():
        model.load_checkpoint(str(checkpoint_path))
        print(f"[Model Engine] Ingested source HARModel checkpoint strictly from {checkpoint_path}")
    else:
        if strict_checkpoint:
            raise FileNotFoundError(f"Source checkpoint missing: {checkpoint_path}")
        print(f"[Model Engine] Note: {checkpoint_path} not found. Using freshly initialized HARModel.")
    return model


def _attach_adaptation_meta(save_ckpt: Path, meta: dict) -> None:
    if not save_ckpt.exists():
        return
    try:
        ckpt = torch.load(save_ckpt, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(save_ckpt, map_location="cpu")
    if isinstance(ckpt, dict):
        ckpt["adaptation_meta"] = meta
        torch.save(ckpt, save_ckpt)


def main():
    parser = argparse.ArgumentParser(description="CAPA-Fi Target Adaptation Engine")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    parser.add_argument("--protocol", type=str, default=None, choices=["closed_set", "partial_75", "partial_50"])
    parser.add_argument("--raw_data_dir", type=str, default=None, help="Override WiMANS directory (e.g. /kaggle/input/datasets/shuokanghuang/wimans)")
    parser.add_argument("--target_env", type=str, default=None, help="Override target environment")
    parser.add_argument("--target_band", type=str, default=None, help="Override target Wi-Fi band")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of adaptation epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override adaptation batch size")
    parser.add_argument("--limit_batches", type=int, default=None, help="Optional max batches per epoch")
    parser.add_argument("--checkpoint", type=str, default=None, help="Source checkpoint path (default: checkpoints/source_model.pt)")
    parser.add_argument("--save_path", type=str, default=None, help="Output adapted checkpoint (default: checkpoints/adapted_<protocol>.pt)")
    parser.add_argument("--results_path", type=str, default=None, help="Output telemetry JSON (default: results/adaptation_history_<protocol>.json)")
    parser.add_argument("--lr", type=float, default=None, help="Override adaptation backbone LR (sets rot_head LR to 2x)")
    parser.add_argument("--allow_synthetic", action="store_true", help="Allow synthetic fallback if dataset/checkpoint missing")
    args = parser.parse_args()

    print("==================================================================")
    print("      CAPA-Fi: Category-Aware Partial Adaptation Engine           ")
    print("==================================================================")

    cfg = load_full_config(Path(args.config))
    if args.protocol is not None:
        cfg["protocol"] = args.protocol
    if args.raw_data_dir is not None:
        cfg["raw_data_dir_override"] = args.raw_data_dir
    if args.target_env is not None:
        cfg["target_env"] = args.target_env
    if args.target_band is not None:
        cfg["target_band"] = args.target_band
    if args.batch_size is not None:
        cfg["batch_size"] = int(args.batch_size)
    if args.lr is not None:
        cfg["learning_rate_backbone"] = float(args.lr)
        cfg["learning_rate_rot_head"] = float(args.lr) * 2.0

    _set_seed(int(cfg["seed"]))
    protocol = str(cfg["protocol"]).strip().lower()
    allowed = sorted(get_protocol_allowed_classes(protocol, cfg))
    backbone_lr = float(cfg.get("learning_rate_backbone", 5.0e-5))
    rot_lr = float(cfg.get("learning_rate_rot_head", backbone_lr * 2.0))
    print(f"[Config] Protocol: {protocol} (allowed={allowed}) | Method: {cfg.get('method')}")
    print(f"[Config] Target: env={cfg['target_env']}, band={cfg['target_band']} | Backbone LR: {backbone_lr} | RotHead LR: {rot_lr}")
    print(f"[Config] Dynamic Category Filtering: {cfg.get('enable_category_filtering')} | Occupancy: {cfg.get('enable_occupancy_weighting')}")

    target_loader = get_target_dataloader(cfg, allow_synthetic=args.allow_synthetic)
    src_ckpt_path = args.checkpoint or str(PROJECT_ROOT / "checkpoints" / "source_model.pt")
    model = load_or_create_model(cfg, source_checkpoint=src_ckpt_path, strict_checkpoint=not args.allow_synthetic)
    trainer = CAPAFiAdaptationEngine(model=model, config=cfg)

    state_before = {name: p.clone().detach().cpu() for name, p in model.slot_head.named_parameters()}
    backbone_before = {name: p.clone().detach().cpu() for name, p in model.backbone.named_parameters()}

    epochs = int(args.epochs if args.epochs is not None else cfg.get("epochs", 5))
    save_ckpt = _resolve_path(args.save_path) if args.save_path else (PROJECT_ROOT / "checkpoints" / f"adapted_{protocol}.pt")
    results_json = _resolve_path(args.results_path) if args.results_path else (PROJECT_ROOT / "results" / f"adaptation_history_{protocol}.json")
    save_ckpt.parent.mkdir(parents=True, exist_ok=True)
    results_json.parent.mkdir(parents=True, exist_ok=True)

    history = trainer.adapt(
        target_loader=target_loader,
        epochs=epochs,
        save_path=str(save_ckpt),
        results_path=str(results_json),
        verbose=True,
        limit_batches=args.limit_batches,
    )

    print("\n---------------- Verification Gate ----------------")
    is_frozen = trainer.verify_classifier_frozen(state_before)
    assert is_frozen, "CRITICAL ERROR: Classifier head weights diverged during adaptation!"

    max_backbone_weight_diff = max(
        (p.detach().cpu() - backbone_before[name]).abs().max().item()
        for name, p in model.backbone.named_parameters()
    )
    print(f"[Verification] max_backbone_weight_diff = {max_backbone_weight_diff:.6e}")
    if max_backbone_weight_diff < 1e-3:
        print(
            f"[WARNING] Stalled adaptation detected: max_backbone_weight_diff "
            f"({max_backbone_weight_diff:.3e}) < 1.0e-3. Consider increasing --lr."
        )

    _attach_adaptation_meta(
        save_ckpt,
        {
            "protocol": protocol,
            "allowed_classes": allowed,
            "target_env": cfg["target_env"],
            "target_band": cfg["target_band"],
            "source_checkpoint": str(_resolve_path(src_ckpt_path)),
            "seed": int(cfg["seed"]),
            "epochs": epochs,
            "batch_size": int(cfg.get("batch_size", 32)),
            "backbone_lr": backbone_lr,
            "rot_lr": rot_lr,
            "adapt_samples": len(target_loader.dataset),
            "max_backbone_weight_diff": max_backbone_weight_diff,
            "classifier_frozen_verified": bool(is_frozen),
        },
    )

    print("\n[SUCCESS] Adaptation completed successfully!")
    print(f"  - Protocol: {protocol} (allowed={allowed})")
    print(f"  - Final Total Loss: {history['loss_total'][-1]:.4f}")
    print(f"  - Final Entropy Loss: {history['loss_entropy'][-1]:.4f}")
    print(f"  - Final Diversity Loss: {history['loss_diversity'][-1]:.4f}")
    print(f"  - Final Mean Confidence: {history['mean_confidence'][-1]:.4f}")
    print(f"  - Checkpoint saved: {save_ckpt}")
    print(f"  - Metrics saved: {results_json}")
    print("==================================================================")


if __name__ == "__main__":
    main()
