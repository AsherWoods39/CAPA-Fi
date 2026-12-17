"""
CAPA-Fi: Source Domain Pre-Training Script

End-to-end supervised training with Hungarian matching + rotation SSL.

Pipeline per batch:
    1. Load labeled source batch (x, target_slots) from DataLoader
    2. Apply augmentation to classification inputs
    3. Construct rotation pair: x_original (label=0) + x_rotated (label=1)
       NOTE: Rotation is subcarrier-axis flip only (dims=[-1]), NOT joint temporal+subcarrier.
             Joint flip (dims=[-2,-1]) causes BiLSTM global mean-pool symmetry:
             forward-pass of reversed time == backward-pass of original → z_orig ≈ z_rot → random guessing.
    4. Forward through backbone → z
    5. Forward z through classifier → logits [B, 6, 7]
    6. Forward z through rotation head → rot_logits [2B, 2]
    7. Hungarian match logits vs target_slots
    8. Compute L_matched_CE + lambda_rot_source × L_rotation
    9. Gradient clip → AdamW step (dual LR groups: backbone vs. rotation head)

Training objective:
    L_source = L_matched_CE + λ_rot_source × L_rotation

Optimizer groups:
    Group 0 (backbone + classifier): lr = learning_rate
    Group 1 (rotation_head):         lr = learning_rate_rot_head  (default 10× backbone LR)

Usage:
    python -m src.models.train_source --config configs/default_config.yaml

NOTE on data contract:
    Source training requires (x [B,3,3000,30], target_slots [B,6]).
"""

import argparse
import logging
import os
from pathlib import Path
import time
from typing import Dict, Optional, Tuple

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

import yaml

from src.dataset import (
    MultiUserCSIDatasetWithPreprocessing,
    _extract_session_id,
    _has_npy_files,
    build_wimans_source_df,
    split_by_session,
)
from src.evaluation.metrics import evaluate_predictions
from src.models.har_model import HARModel
from src.models.losses import MatchedCrossEntropyLoss, SourceTrainingLoss
from src.utils.augmentation import CSIAugmentor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# =============================================================================
# Fallback Source Dataset
# =============================================================================

class SourceTrainingDataset(Dataset):
    """
    Synthetic source training dataset fallback.

    Returns:
        x: CSI tensor [C, T, S] = [3, 3000, 30]
        target_slots: Activity class indices [M] = [6], values in {0..6}
    """

    def __init__(
        self,
        num_samples: int = 256,
        channels: int = 3,
        time_steps: int = 3000,
        subcarriers: int = 30,
        num_slots: int = 6,
        total_classes: int = 7,
    ):
        self.num_samples = num_samples
        self.channels = channels
        self.time_steps = time_steps
        self.subcarriers = subcarriers
        self.num_slots = num_slots
        self.total_classes = total_classes

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.randn(self.channels, self.time_steps, self.subcarriers)
        target_slots = torch.randint(0, self.total_classes, (self.num_slots,))
        return x, target_slots


def create_rotation_pair(
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Create a self-supervised rotation pair from a batch of CSI tensors.

    ROTATION STRATEGY: Subcarrier-axis frequency inversion (dims=[-1]) ONLY.

    Why NOT joint temporal+subcarrier flip (dims=[-2,-1]):
        The backbone uses a Bidirectional LSTM + global temporal mean-pool.
        Flipping the time axis makes the BiLSTM forward pass trace the
        backward-pass trajectory of the original sequence. After mean-pooling
        over all T=375 steps, the two embeddings differ only by a feature
        permutation inside z, making the rotation head unable to distinguish
        them → constant 0.693 (ln 2) random-guessing loss.

        Subcarrier-axis inversion reverses the frequency bin ordering
        (low ↔ high OFDM subcarriers) without touching the temporal axis,
        producing maximally distinct embeddings that break the BiLSTM symmetry.

    Args:
        x: Original CSI tensor [B, C, T, S]

    Returns:
        x_combined: Concatenated [2B, C, T, S] (original + freq-inverted)
        rot_labels: [2B] rotation labels (0=original, 1=freq-inverted)
        z_split_size: B (for splitting z after backbone)
    """
    B = x.shape[0]

    # Subcarrier-axis frequency inversion: reverse OFDM bin ordering (low <-> high)
    # dims=[-1] touches only the S=30 subcarrier dimension, leaving T=3000 intact.
    x_rotated = torch.flip(x, dims=[-1])

    # Concatenate along batch dimension
    x_combined = torch.cat([x, x_rotated], dim=0)  # [2B, C, T, S]

    # Rotation labels: 0 for original, 1 for freq-inverted
    rot_labels = torch.cat([
        torch.zeros(B, dtype=torch.long, device=x.device),
        torch.ones(B, dtype=torch.long, device=x.device),
    ])  # [2B]

    return x_combined, rot_labels, B


# =============================================================================
# Training Loop
# =============================================================================

def train_one_epoch(
    model: HARModel,
    dataloader: DataLoader,
    loss_fn: SourceTrainingLoss,
    optimizer: torch.optim.Optimizer,
    augmentor: Optional[CSIAugmentor],
    device: torch.device,
    epoch: int,
    limit_batches: Optional[int] = None,
    log_interval: int = 5,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Dict[str, float]:
    """
    Train for one epoch.

    Returns:
        Dict with average loss values for the epoch.
    """
    model.train()
    use_amp = device.type == "cuda"
    if scaler is None:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    running_total = 0.0
    running_ce = 0.0
    running_rot = 0.0
    num_batches = 0
    total_batches = min(len(dataloader), limit_batches) if limit_batches else len(dataloader)

    for batch_idx, (x, target_slots) in enumerate(dataloader):
        batch_start = time.time()
        x = x.to(device)                         # [B, C, T, S]
        target_slots = target_slots.to(device)   # [B, M]

        # --- Apply augmentation (classification inputs only) ---
        if augmentor is not None:
            x_aug = augmentor(x)
        else:
            x_aug = x

        # --- Create rotation pair ---
        # x_combined: [2B, C, T, S], rot_labels: [2B]
        x_combined, rot_labels, B = create_rotation_pair(x_aug)

        # --- Forward pass + loss under CUDA AMP (no-op on CPU) ---
        # Run classifier only on original samples z_combined[:B] (skip rotated half)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=use_amp):
            z_combined = model.backbone(x_combined)          # [2B, D]
            logits = model.classifier(z_combined[:B])        # [B, M, K+1]
            rot_logits = model.forward_rotation(z_combined)  # [2B, 2]
            losses = loss_fn(logits, target_slots, rot_logits, rot_labels)

        # --- Scaled backprop + gradient clip ---
        scaler.scale(losses["total"]).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        # --- Accumulate metrics ---
        running_total += losses["total"].item()
        running_ce += losses["matched_ce"].item()
        running_rot += losses["rotation"].item()
        num_batches += 1

        batch_duration = time.time() - batch_start
        if batch_idx == 0 or (batch_idx + 1) % log_interval == 0 or (batch_idx + 1) == total_batches:
            logger.info(
                f"  Epoch {epoch} | Batch {batch_idx + 1}/{total_batches} ({batch_duration:.1f}s/batch) | "
                f"Loss: {losses['total'].item():.4f} "
                f"(CE: {losses['matched_ce'].item():.4f}, "
                f"Rot: {losses['rotation'].item():.4f})"
            )

        if limit_batches is not None and (batch_idx + 1) >= limit_batches:
            logger.info(f"  [Epoch {epoch}] Reached limit of {limit_batches} batches.")
            break

    avg_metrics = {
        "total": running_total / max(num_batches, 1),
        "matched_ce": running_ce / max(num_batches, 1),
        "rotation": running_rot / max(num_batches, 1),
    }

    return avg_metrics


def validate_one_epoch(
    model: HARModel,
    dataloader: DataLoader,
    loss_fn: SourceTrainingLoss,
    device: torch.device,
    limit_batches: Optional[int] = None,
) -> Dict[str, float]:
    """
    Evaluate model on the validation split.

    Returns:
        Dict with matched_ce, slot_wise_accuracy, active_slot_accuracy, and occupancy_mae.
    """
    model.eval()
    use_amp = device.type == "cuda"
    ce_criterion = loss_fn.matched_ce if hasattr(loss_fn, "matched_ce") else MatchedCrossEntropyLoss()

    running_ce = 0.0
    total_samples = 0
    all_logits = []
    all_targets = []

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
        for batch_idx, (x, target_slots) in enumerate(dataloader):
            x = x.to(device)
            target_slots = target_slots.to(device)

            logits, _ = model(x)
            ce_loss = ce_criterion(logits, target_slots)

            batch_size = x.size(0)
            running_ce += ce_loss.item() * batch_size
            total_samples += batch_size

            all_logits.append(logits.detach().float().cpu())
            all_targets.append(target_slots.detach().cpu())

            if limit_batches is not None and (batch_idx + 1) >= limit_batches:
                break

    if total_samples == 0:
        return {
            "matched_ce": float("inf"),
            "slot_wise_accuracy": 0.0,
            "active_slot_accuracy": 0.0,
            "occupancy_mae": 0.0,
            "macro_f1": 0.0,
            "macro_f1_active": 0.0,
            "per_class_f1": {},
        }

    logits_cat = torch.cat(all_logits, dim=0)
    targets_cat = torch.cat(all_targets, dim=0)
    eval_metrics = evaluate_predictions(
        logits_cat,
        targets_cat,
        num_classes=logits_cat.shape[-1],
    )

    return {
        "matched_ce": running_ce / total_samples,
        "slot_wise_accuracy": eval_metrics["slot_wise_accuracy"],
        "active_slot_accuracy": eval_metrics["active_slot_accuracy"],
        "occupancy_mae": eval_metrics["occupancy_mae"],
        "macro_f1": eval_metrics["macro_f1"],
        "macro_f1_active": eval_metrics["macro_f1_active"],
        "per_class_f1": eval_metrics["per_class_f1"],
    }


def train_source(
    config: Dict,
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    limit_batches: Optional[int] = None,
    log_interval: int = 5,
    resume: bool = False,
) -> HARModel:
    """
    Full source domain pre-training pipeline.

    Args:
        config: Parsed YAML configuration dictionary.
        epochs_override: Optional CLI override for number of training epochs.
        batch_size_override: Optional CLI override for batch size.
        limit_batches: Optional limit on batches per epoch (for quick testing).
        log_interval: Batch logging interval (always logs batch 1).
        resume: If True, resume from checkpoints/source_resume.pt when available.

    Returns:
        Trained HARModel instance.
    """
    # --- Validate config ---
    source_cfg = config.get("source_training", {})
    lambda_rot_source = source_cfg.get("lambda_rot_source", None)

    if lambda_rot_source is None:
        raise ValueError(
            "source_training.lambda_rot_source is not set in the config. "
            "This value is required for source training and must be decided by the team. "
            "Do not hard-code a default — set it explicitly in configs/default_config.yaml."
        )

    batch_size = batch_size_override if batch_size_override is not None else source_cfg.get("batch_size", 32)
    epochs = epochs_override if epochs_override is not None else source_cfg.get("epochs", 50)

    # --- Device setup ---
    system_cfg = config.get("system", {})
    device_str = system_cfg.get("device", "cuda")
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # --- Seed for reproducibility ---
    seed = system_cfg.get("seed", 42)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # --- Build model ---
    model = HARModel.from_config(config).to(device)
    logger.info(f"Model created. Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # --- Build datasets (direct from WiMANS annotation.csv, session-grouped split) ---
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    raw_dir = data_cfg.get("raw_data_dir", "data/raw/WiMANS")
    proc_dir = data_cfg.get("processed_dir", "data/processed/WiMANS")
    chosen_dir = proc_dir if _has_npy_files(proc_dir) else raw_dir
    num_slots = int(model_cfg.get("max_users_M", 6))
    val_ratio = float(source_cfg.get("val_ratio", 0.15))
    source_env = source_cfg.get("source_env", "classroom")
    source_band = source_cfg.get("source_band", "5GHz")

    default_workers = min(2, os.cpu_count() or 0) if torch.cuda.is_available() else 0
    num_workers = (
        int(system_cfg["num_workers"])
        if system_cfg.get("num_workers") is not None
        else default_workers
    )
    pin_memory = system_cfg.get("pin_memory", True) if torch.cuda.is_available() else False
    is_kaggle = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or os.path.exists("/kaggle")
    disk_cache_dir = source_cfg.get("disk_cache_dir", "/tmp/capa_fi_cache" if is_kaggle else None)
    max_ram_cache_mb = 0 if num_workers > 0 else int(source_cfg.get("max_ram_cache_mb", 1024))

    filtered_df = None
    try:
        filtered_df = build_wimans_source_df(
            raw_data_dir=chosen_dir,
            source_env=source_env,
            source_band=source_band,
            num_slots=num_slots,
        )
        logger.info(
            f"Built WiMANS source domain directly from annotation.csv "
            f"(env={source_env}, band={source_band}, valid_rows={len(filtered_df)})"
        )
    except FileNotFoundError as e:
        logger.warning(f"{e} Falling back to synthetic SourceTrainingDataset.")

    if filtered_df is not None and len(filtered_df) > 0:
        train_df, val_df = split_by_session(filtered_df, val_ratio=val_ratio, seed=seed)
        train_sessions = set(train_df["label"].astype(str).map(_extract_session_id))
        val_sessions = set(val_df["label"].astype(str).map(_extract_session_id))
        session_overlap = train_sessions & val_sessions
        assert len(session_overlap) == 0, f"Session leakage detected: {session_overlap}"
        logger.info(
            f"Session-grouped split (val_ratio={val_ratio}): "
            f"train={len(train_df)} rows ({len(train_sessions)} sessions), "
            f"val={len(val_df)} rows ({len(val_sessions)} sessions), "
            f"session_overlap={len(session_overlap)}"
        )

        common_ds_kwargs = dict(
            data_dir=chosen_dir,
            fixed_length=data_cfg.get("window_size_T", 3000),
            num_slots=num_slots,
            in_channels=data_cfg.get("channels_C", 3),
            subcarriers=data_cfg.get("subcarriers_S", 30),
            disk_cache_dir=disk_cache_dir,
            max_ram_cache_mb=max_ram_cache_mb,
            auto_download=False,
            strict=False,
        )
        train_ds = MultiUserCSIDatasetWithPreprocessing(annotations_df=train_df, **common_ds_kwargs)
        val_ds = MultiUserCSIDatasetWithPreprocessing(annotations_df=val_df, **common_ds_kwargs)
    else:
        logger.info("Using synthetic fallback SourceTrainingDataset")
        train_ds = SourceTrainingDataset(
            channels=data_cfg.get("channels_C", 3),
            time_steps=data_cfg.get("window_size_T", 3000),
            subcarriers=data_cfg.get("subcarriers_S", 30),
            num_slots=num_slots,
            total_classes=model_cfg.get("total_classes", 7),
        )
        val_ds = SourceTrainingDataset(
            num_samples=64,
            channels=data_cfg.get("channels_C", 3),
            time_steps=data_cfg.get("window_size_T", 3000),
            subcarriers=data_cfg.get("subcarriers_S", 30),
            num_slots=num_slots,
            total_classes=model_cfg.get("total_classes", 7),
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=len(train_ds) >= batch_size,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=(num_workers > 0),
    )

    # --- Build loss function ---
    no_person_weight = float(source_cfg.get("no_person_weight", 0.25))
    loss_fn = SourceTrainingLoss(
        lambda_rot_source=lambda_rot_source,
        no_person_weight=no_person_weight,
        num_classes=int(model_cfg.get("total_classes", 7)),
    )

    # --- Build optimizer (dual learning-rate groups) ---
    backbone_lr = source_cfg.get("learning_rate", 1e-3)
    rot_lr = source_cfg.get(
        "learning_rate_rot_head",
        backbone_lr * 2.0,   # Balanced 2x backbone rate so rot_head doesn't saturate early
    )
    weight_decay = source_cfg.get("weight_decay", 1e-4)

    # Separate rotation head from backbone+classifier parameters
    rot_head_params = list(model.rotation_head.parameters())
    rot_head_ids = {id(p) for p in rot_head_params}
    base_params = [p for p in model.parameters() if id(p) not in rot_head_ids]

    optimizer = AdamW(
        [
            {"params": base_params,    "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": rot_head_params, "lr": rot_lr,      "weight_decay": weight_decay},
        ]
    )

    # --- Build scheduler & AMP GradScaler ---
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # --- Build augmentor ---
    augmentor = CSIAugmentor()

    # --- Ensure checkpoint directory exists ---
    checkpoint_path = source_cfg.get("checkpoint_path", "checkpoints/source_model.pt")
    resume_path = source_cfg.get(
        "resume_checkpoint_path",
        str(Path(checkpoint_path).with_name("source_resume.pt")),
    )
    os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(resume_path) or ".", exist_ok=True)

    # --- Optional resume from checkpoints/source_resume.pt ---
    start_epoch = 1
    best_val_score = float("-inf")
    if resume and os.path.isfile(resume_path):
        resume_ckpt = model.load_checkpoint(resume_path, load_optimizer=optimizer)
        if "scheduler" in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt["scheduler"])
        if use_amp and "scaler" in resume_ckpt:
            scaler.load_state_dict(resume_ckpt["scaler"])
        best_val_score = float(resume_ckpt.get("best_val_score", float("-inf")))
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        logger.info(
            f"Resumed training from {resume_path} at epoch {start_epoch} "
            f"(best_val_score={best_val_score:.4f})"
        )

    # --- Training loop ---
    logger.info(f"Starting source training for epochs {start_epoch}..{epochs}")
    logger.info(f"  lambda_rot_source = {lambda_rot_source}, no_person_weight = {no_person_weight}")
    logger.info(f"  batch_size = {batch_size}, num_workers = {num_workers}, amp = {use_amp}")
    logger.info(f"  learning_rate (backbone)  = {backbone_lr}")
    logger.info(f"  learning_rate (rot_head)  = {rot_lr}  ({rot_lr / max(backbone_lr, 1e-12):.1f}x backbone)")
    logger.info(f"  rotation_axis = subcarrier-only (dims=[-1])  [BiLSTM-safe]")
    if limit_batches is not None:
        logger.info(f"  limit_batches = {limit_batches} batches/epoch")

    for epoch in range(start_epoch, epochs + 1):
        start_time = time.time()

        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            augmentor=augmentor,
            device=device,
            epoch=epoch,
            limit_batches=limit_batches,
            log_interval=log_interval,
            scaler=scaler,
        )

        val_metrics = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            loss_fn=loss_fn,
            device=device,
            limit_batches=limit_batches,
        )

        val_score = (
            0.6 * val_metrics["active_slot_accuracy"]
            + 0.4 * val_metrics["slot_wise_accuracy"]
            - 0.1 * val_metrics["occupancy_mae"]
        )

        scheduler.step()
        elapsed = time.time() - start_time

        per_cls_str = ", ".join(
            f"{k}:{v:.2f}" for k, v in val_metrics.get("per_class_f1", {}).items()
        )
        logger.info(
            f"Epoch {epoch}/{epochs} | "
            f"Train Total: {train_metrics['total']:.4f} "
            f"(CE: {train_metrics['matched_ce']:.4f}, Rot: {train_metrics['rotation']:.4f}) | "
            f"Val Score: {val_score:.4f}, CE: {val_metrics['matched_ce']:.4f}, "
            f"SlotAcc: {val_metrics['slot_wise_accuracy']:.4f}, "
            f"ActiveAcc: {val_metrics['active_slot_accuracy']:.4f}, "
            f"OccMAE: {val_metrics['occupancy_mae']:.4f}, "
            f"ActiveF1: {val_metrics.get('macro_f1_active', 0.0):.4f} | "
            f"LR: {scheduler.get_last_lr()[0]:.6f} | "
            f"Time: {elapsed:.1f}s"
        )
        if per_cls_str:
            logger.info(f"  Val Per-Class F1 -> {per_cls_str}")

        # --- Save lightweight best model checkpoint using composite score (after Epoch 2 warmup) ---
        warmup_done = (epoch >= 2) or (epochs < 2)
        if warmup_done and val_score > best_val_score:
            best_val_score = val_score
            model.save_checkpoint(
                path=checkpoint_path,
                epoch=epoch,
                optimizer=None,
                config=config,
            )
            ckpt_mb = Path(checkpoint_path).stat().st_size / (1024 * 1024)
            logger.info(
                f"  -> Saved best checkpoint to {checkpoint_path} "
                f"(val_score={best_val_score:.4f}, ActiveAcc={val_metrics['active_slot_accuracy']:.4f}, size={ckpt_mb:.2f} MB)"
            )

        # --- Save resumable checkpoint every epoch ---
        resume_state = {
            "backbone": model.backbone.state_dict(),
            "classifier": model.classifier.state_dict(),
            "rotation_head": model.rotation_head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_val_score": best_val_score,
            "config": config,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        }
        tmp_resume_path = f"{resume_path}.tmp"
        torch.save(resume_state, tmp_resume_path)
        os.replace(tmp_resume_path, resume_path)
        resume_mb = Path(resume_path).stat().st_size / (1024 * 1024)
        logger.info(f"  -> Saved resume checkpoint to {resume_path} (size={resume_mb:.2f} MB)")

    return model


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="CAPA-Fi Source Domain Pre-Training (Member 2)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs (e.g. --epochs 1)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Override batch size (e.g. --batch_size 4 to run faster on CPU)",
    )
    parser.add_argument(
        "--limit_batches",
        type=int,
        default=None,
        help="Limit number of batches per epoch (e.g. --limit_batches 3 for testing)",
    )
    parser.add_argument(
        "--log_interval",
        type=int,
        default=5,
        help="Batch logging frequency (default: 5, always logs batch 1)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from checkpoints/source_resume.pt if available",
    )
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Run training
    train_source(
        config=config,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        limit_batches=args.limit_batches,
        log_interval=args.log_interval,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
