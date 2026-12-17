"""
CAPA-Fi: Target Adaptation Engine Runner & Verification Pipeline

Executes:
1. Ingestion of configs/default_config.yaml
2. Ingestion of source model checkpoint (checkpoints/source_model.pt) or architectural fallback
3. Loading of target dataset directly from WiMANS annotation.csv (or synthetic CSI fallback)
4. Full multi-epoch adaptation loop using CAPAFiAdaptationEngine
5. Verification of frozen classifier bitwise invariant
6. Persistence of adapted checkpoint (checkpoints/adapted_model.pt) and telemetry (results/adaptation_history.json)
"""

import argparse
import os
import sys
from pathlib import Path
import json
import yaml
import torch
from torch.utils.data import DataLoader, TensorDataset

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptation.trainer import TargetAdaptationTrainer, CAPAFiAdaptationEngine
from src.dataset import (
    MultiUserCSIDatasetWithPreprocessing,
    _extract_session_id,
    _has_npy_files,
    build_wimans_target_df,
    split_by_session,
)
from src.models.har_model import HARModel


def load_full_config(config_path: Path) -> dict:
    """Loads configuration and merges model/adaptation sections cleanly."""
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file missing at {config_path}")
    
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    
    # Merge adaptation block with essential model and system settings
    adapt_cfg = cfg.get("adaptation", {})
    model_cfg = cfg.get("model", {})
    system_cfg = cfg.get("system", {})
    data_cfg = cfg.get("data", {})
    
    merged = dict(adapt_cfg)
    raw_device = system_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    if raw_device.startswith("cuda") and not torch.cuda.is_available():
        raw_device = "cpu"
    merged["device"] = raw_device
    merged["seed"] = system_cfg.get("seed", 42)
    merged["num_classes"] = model_cfg.get("num_activity_classes_K", 6)
    merged["total_classes"] = model_cfg.get("total_classes", 7)
    merged["num_slots"] = model_cfg.get("max_users_M", 6)
    merged["latent_dim"] = model_cfg.get("latent_dim_D", 256)
    merged["channels"] = data_cfg.get("channels_C", 3)
    merged["time_steps"] = data_cfg.get("window_size_T", 3000)
    merged["subcarriers"] = data_cfg.get("subcarriers_S", 30)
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


def get_target_dataloader(config: dict) -> DataLoader:
    """
    Loads the 70% session-grouped target_adapt split directly from WiMANS annotation.csv
    (filtering unmapped activities and holding out 30% target_test sessions),
    falling back to synthetic streaming dataset if raw .npy files are not yet present.
    """
    raw_dir = PROJECT_ROOT / "data" / "raw" / "WiMANS"
    proc_dir = PROJECT_ROOT / "data" / "processed" / "WiMANS"
    chosen_dir = proc_dir if _has_npy_files(proc_dir) else raw_dir

    if _has_npy_files(chosen_dir):
        try:
            filtered_df = build_wimans_target_df(
                raw_data_dir=chosen_dir,
                target_env=config.get("target_env", "meeting_room"),
                target_band=config.get("target_band", "2.4GHz"),
                num_slots=config["num_slots"],
            )
            adapt_df, test_df = split_by_session(
                filtered_df, val_ratio=0.30, seed=int(config.get("seed", 42))
            )
            adapt_sessions = set(adapt_df["label"].astype(str).map(_extract_session_id))
            test_sessions = set(test_df["label"].astype(str).map(_extract_session_id))
            overlap = adapt_sessions & test_sessions
            assert len(overlap) == 0, f"Session leakage detected between target_adapt and target_test: {overlap}"
            print(
                f"[Data Engine] WiMANS target domain (env={config.get('target_env')}, band={config.get('target_band')}): "
                f"valid={len(filtered_df)} | target_adapt={len(adapt_df)} rows ({len(adapt_sessions)} sessions) | "
                f"target_test held out={len(test_df)} rows ({len(test_sessions)} sessions) | "
                f"session_overlap={len(overlap)}"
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
                batch_size=config.get("batch_size", 32),
                shuffle=True,
                num_workers=num_workers,
                pin_memory=torch.cuda.is_available(),
                persistent_workers=(num_workers > 0),
            )
            print(f"[Data Engine] Loaded real target_adapt DataLoader ({len(ds)} samples from {chosen_dir})")
            return loader
        except Exception as e:
            print(f"[Data Engine] Real dataset fallback triggered ({e}). Using synthetic target CSI streaming.")
    else:
        print(f"[Data Engine] No .npy files found in {chosen_dir} (dataset not yet downloaded). Using synthetic target CSI streaming.")


    # Synthetic fallback: 64 samples for 2 full batches
    B_total = 64
    C = config["channels"]
    T = config["time_steps"]
    S = config["subcarriers"]
    
    x_synthetic = torch.randn(B_total, C, T, S, dtype=torch.float32)
    dataset = TensorDataset(x_synthetic)
    loader = DataLoader(
        dataset,
        batch_size=config.get("batch_size", 32),
        shuffle=True
    )
    print(f"[Data Engine] Synthesized target CSI DataLoader: {B_total} samples (Shape: {list(x_synthetic.shape[1:])})")
    return loader


def load_or_create_model(config: dict, source_checkpoint: str = None) -> torch.nn.Module:
    """
    Loads Member 2's source HARModel from checkpoints/source_model.pt if available,
    falling back to initialized HARModel (or MockHARModel if needed).
    """
    checkpoint_path = Path(source_checkpoint) if source_checkpoint else (PROJECT_ROOT / "checkpoints" / "source_model.pt")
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
        print(f"[Model Engine] Note: {checkpoint_path} not found. Using freshly initialized HARModel.")
        
    return model


def main():
    parser = argparse.ArgumentParser(description="CAPA-Fi Target Adaptation Engine")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    parser.add_argument("--epochs", type=int, default=None, help="Override number of adaptation epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override adaptation batch size")
    parser.add_argument("--limit_batches", type=int, default=None, help="Optional max batches per epoch")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional source checkpoint path")
    parser.add_argument("--lr", type=float, default=None, help="Override adaptation backbone LR (sets rot_head LR to 2x)")
    args = parser.parse_args()

    print("==================================================================")
    print("      CAPA-Fi: Category-Aware Partial Adaptation Engine           ")
    print("==================================================================")
    
    # 1. Load Configuration
    cfg = load_full_config(Path(args.config))
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["learning_rate_backbone"] = float(args.lr)
        cfg["learning_rate_rot_head"] = float(args.lr) * 2.0
    backbone_lr = float(cfg.get("learning_rate_backbone", 5.0e-5))
    rot_lr = float(cfg.get("learning_rate_rot_head", backbone_lr * 2.0))
    print(f"[Config] Method: {cfg.get('method')} | Backbone LR: {backbone_lr} | RotHead LR: {rot_lr}")
    print(f"[Config] Dynamic Category Filtering: {cfg.get('enable_category_filtering')} | Occupancy: {cfg.get('enable_occupancy_weighting')}")
    
    # 2. Ingest Target DataLoader (70% target_adapt sessions only)
    target_loader = get_target_dataloader(cfg)
    
    # 3. Ingest Model
    model = load_or_create_model(cfg, source_checkpoint=args.checkpoint)
    
    # 4. Instantiate Adaptation Engine
    trainer = CAPAFiAdaptationEngine(model=model, config=cfg)
    
    # 5. Snapshot classifier and backbone states before adaptation
    state_before = {
        name: p.clone().detach().cpu() for name, p in model.slot_head.named_parameters()
    }
    backbone_before = {
        name: p.clone().detach().cpu() for name, p in model.backbone.named_parameters()
    }
    
    # 6. Execute Multi-Epoch Adaptation Loop
    epochs = int(args.epochs if args.epochs is not None else cfg.get("epochs", 5))
    save_ckpt = PROJECT_ROOT / "checkpoints" / "adapted_model.pt"
    results_json = PROJECT_ROOT / "results" / "adaptation_history.json"
    
    history = trainer.adapt(
        target_loader=target_loader,
        epochs=epochs,
        save_path=str(save_ckpt),
        results_path=str(results_json),
        verbose=True,
        limit_batches=args.limit_batches,
    )
    
    # 7. Verification Gate: Classifier Invariance & Backbone Weight Delta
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
    
    print("\n[SUCCESS] Adaptation completed successfully!")
    print(f"  - Final Total Loss: {history['loss_total'][-1]:.4f}")
    print(f"  - Final Entropy Loss: {history['loss_entropy'][-1]:.4f}")
    print(f"  - Final Diversity Loss: {history['loss_diversity'][-1]:.4f}")
    print(f"  - Final Mean Confidence: {history['mean_confidence'][-1]:.4f}")
    print(f"  - Checkpoint saved: {save_ckpt}")
    print(f"  - Metrics saved: {results_json}")
    print("==================================================================")


if __name__ == "__main__":
    main()
