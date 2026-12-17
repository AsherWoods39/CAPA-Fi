from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.adaptation.confidence_masking import (
    CategoryMaskEngine,
    compute_occupancy,
    compute_probs,
    compute_sample_confidence,
    compute_weights_and_masks,
)
from src.adaptation.loss_engine import CAPAFiLossEngine


class EpochMetrics(float):
    """
    Subclass of float that preserves scalar float behavior for test assertions,
    while offering dictionary-like access to rich batch telemetry.
    """
    def __new__(cls, value: float, metrics: Optional[Dict[str, float]] = None):
        instance = super().__new__(cls, value)
        instance.metrics = metrics or {}
        return instance

    def __getitem__(self, item: str) -> float:
        return self.metrics[item]

    def __contains__(self, item: str) -> bool:
        return item in self.metrics

    def keys(self):
        return self.metrics.keys()

    def get(self, item: str, default: Any = None) -> Any:
        return self.metrics.get(item, default)


class TargetAdaptationTrainer:
    """
    CAPA-Fi Target Domain Adaptation Engine & Training Harness.
    
    Implements:
    - Source hypothesis preservation via strictly frozen classifier g_θ (∇_g_θ = 0)
    - Trainable spatial-temporal feature backbone f_θ and rotation SSL head h_ψ
    - Sample-level uncertainty weighting (w_i)
    - Dynamic Category Presence Masking (γ_k) with EMA smoothing
    - Multi-user occupancy gating (p_occ)
    - Full multi-epoch adaptation loop with checkpoint persistence and metric telemetry
    """
    def __init__(self, model: torch.nn.Module, config: Dict[str, Any]):
        self.config = config
        
        # Determine device & move model (gracefully fall back to CPU if CUDA is unavailable)
        device_str = str(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        if device_str.startswith("cuda") and not torch.cuda.is_available():
            device_str = "cpu"
        self.device = torch.device(device_str)
        self.model = model.to(self.device)
        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        
        # Freeze classifier, unfreeze backbone + rotation head
        if hasattr(model, "slot_head"):
            for param in model.slot_head.parameters():
                param.requires_grad = False
        if hasattr(model, "backbone"):
            for param in model.backbone.parameters():
                param.requires_grad = True
        if hasattr(model, "rot_head"):
            for param in model.rot_head.parameters():
                param.requires_grad = True
        
        # Optimizer on TRAINABLE parameters only (deduplicating alias modules like rot_head/rotation_head)
        lr = float(config.get("learning_rate_backbone", config.get("lr", 5.0e-5)))
        rot_lr = float(config.get("learning_rate_rot_head", lr * 2.0))
        weight_decay = float(config.get("weight_decay", 1.0e-4))

        rot_module = getattr(model, "rot_head", getattr(model, "rotation_head", None))
        rot_param_ids = (
            {id(p) for p in rot_module.parameters() if p.requires_grad}
            if rot_module is not None
            else set()
        )
        base_params = []
        rot_params = []
        seen_ids = set()
        for param in model.parameters():
            if not param.requires_grad or id(param) in seen_ids:
                continue
            seen_ids.add(id(param))
            if id(param) in rot_param_ids:
                rot_params.append(param)
            else:
                base_params.append(param)

        param_groups = []
        if base_params:
            param_groups.append({"params": base_params, "lr": lr})
        if rot_params:
            param_groups.append({"params": rot_params, "lr": rot_lr})

        self.optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=weight_decay,
        )
        
        # Adaptation method & ablation toggles
        self.method = str(config.get("method", "capa_fi")).lower()
        self.enable_category_filtering = bool(
            config.get("enable_category_filtering", self.method == "capa_fi")
        )
        self.enable_occupancy = bool(
            config.get("enable_occupancy_weighting", self.method in ["capa_fi", "mu_shot_fi"])
        )
        self.enable_confidence_weighting = bool(config.get("enable_confidence_weighting", True))
        self.enable_rotation_loss = bool(config.get("enable_rotation_loss", True))
        
        # Loss engine
        lambda_rot = 0.0 if self.method == "shot" or not self.enable_rotation_loss else float(config.get("lambda_rot", 0.5))
        self.loss_engine = CAPAFiLossEngine(
            lambda_ent=float(config.get("lambda_ent", 1.0)),
            lambda_div=float(config.get("lambda_div", 0.5)),
            lambda_rot=lambda_rot,
        ).to(self.device)
        
        # Masking engine (stateful)
        num_classes = int(config.get("total_classes", config.get("num_classes", 7)))
        self.num_classes = num_classes
        self.tau_conf = float(config.get("tau_conf", 0.15))
        
        self.mask_engine = CategoryMaskEngine(
            num_classes=num_classes,
            tau_conf=self.tau_conf,
            momentum=float(config.get("ema_decay_beta", config.get("momentum", 0.90))),
            tau_thresh=float(config.get("tau_thresh", 0.05)),
            tau_temp=float(config.get("tau_temp", 0.04)),
        ).to(self.device)
        
        self.last_epoch_metrics: Dict[str, float] = {}
    
    def adapt_epoch(
        self,
        target_loader: DataLoader,
        limit_batches: Optional[int] = None,
    ) -> EpochMetrics:
        """
        Runs one adaptation epoch over the unlabeled target DataLoader.
        
        Returns:
            EpochMetrics (float subclass): average loss scalar that also exposes
            per-component telemetry via dictionary keys.
        """
        self.model.train()
        # Keep BatchNorm running statistics frozen against target occupancy/domain shift
        for m in self.model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.eval()
        
        running_totals = {
            "loss_total": 0.0,
            "loss_entropy": 0.0,
            "loss_diversity": 0.0,
            "loss_rotation": 0.0,
            "mean_confidence": 0.0,
            "active_classes_count": 0.0,
            "occupancy_factor": 0.0,
        }
        batch_count = 0
        
        for batch_idx, batch in enumerate(target_loader):
            # Unpack target input tensor regardless of DataLoader schema
            if isinstance(batch, (list, tuple)):
                x_target = batch[0]
            elif isinstance(batch, dict):
                x_target = batch.get("x", batch.get("x_csi", batch.get("x_target")))
            else:
                x_target = batch
            
            x_target = x_target.to(self.device)
            
            # Subcarrier-axis frequency inversion (dims=[-1] only).
            # We deliberately avoid flipping the temporal axis (dims=[-2]) because
            # the BiLSTM + global mean-pool makes z(x_flipped_time) ≈ z(x_orig),
            # reducing the rotation task to random guessing (loss stuck at 0.693).
            # Reversing only the OFDM subcarrier ordering breaks this symmetry
            # while remaining a valid self-supervised pretext task.
            x_target_180 = torch.flip(x_target, dims=[-1])
            
            # Forward passes + loss under CUDA AMP (no-op on CPU)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                # Forward pass: original
                logits, z = self.model(x_target)
                rot_logits_0 = self.model.forward_rotation(z)
                
                # Forward pass: freq-inverted (backbone only; skip redundant classifier pass)
                if hasattr(self.model, "backbone"):
                    z_180 = self.model.backbone(x_target_180)
                else:
                    _, z_180 = self.model(x_target_180)
                rot_logits_180 = self.model.forward_rotation(z_180)
                
                logits_fp32 = logits.float()
                probs_fp32 = compute_probs(logits_fp32)
                if hasattr(self.mask_engine, "update_mask"):
                    gamma_k, mean_conf = self.mask_engine.update_mask(logits_fp32)
                    w_i = compute_sample_confidence(probs_fp32, tau_conf=self.tau_conf)
                    p_occ = compute_occupancy(probs_fp32)
                else:
                    w_i, gamma_k, p_occ = compute_weights_and_masks(
                        logits_fp32, self.mask_engine, tau_conf=self.tau_conf
                    )
                    mean_conf = w_i.mean()
                
                # Apply ablation / baseline overrides if specified
                if not self.enable_category_filtering:
                    gamma_k = torch.ones_like(gamma_k)
                if not self.enable_occupancy:
                    p_occ = torch.ones_like(p_occ)
                
                # Format rotation SSL inputs
                B = rot_logits_0.shape[0]
                rot_logits = torch.cat([rot_logits_0, rot_logits_180], dim=0)
                rot_targets = torch.cat([
                    torch.zeros(B, dtype=torch.long, device=rot_logits_0.device),
                    torch.ones(B, dtype=torch.long, device=rot_logits_180.device),
                ], dim=0)
                
                # Compute loss
                loss_dict = self.loss_engine(
                    logits=logits,
                    rot_logits=rot_logits,
                    rot_targets=rot_targets,
                    category_mask=gamma_k,
                    occupancy_weight=p_occ if self.enable_occupancy else None,
                    confidence_weight=w_i if self.enable_confidence_weighting else None,
                )
                
                total_loss_val = loss_dict.get("loss_total", loss_dict["loss"])
            
            # Scaled backward pass, gradient clip & optimization step
            self.optimizer.zero_grad()
            self.scaler.scale(total_loss_val).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                max_norm=1.0,
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            # Accumulate telemetry
            active_cnt = (gamma_k[1:] > 0.5).sum().item() if gamma_k.shape[0] == 7 else (gamma_k > 0.5).sum().item()
            conf_val = float(mean_conf.item() if hasattr(mean_conf, "item") else mean_conf)
            
            batch_count += 1
            running_totals["loss_total"] += total_loss_val.item()
            running_totals["loss_entropy"] += loss_dict.get("loss_entropy", loss_dict["loss_ent"]).item()
            running_totals["loss_diversity"] += loss_dict.get("loss_diversity", loss_dict["loss_div"]).item()
            running_totals["loss_rotation"] += loss_dict.get("loss_rotation", loss_dict["loss_rot"]).item()
            running_totals["mean_confidence"] += conf_val
            running_totals["active_classes_count"] += float(active_cnt)
            running_totals["occupancy_factor"] += float(p_occ.mean().item())

            if limit_batches is not None and batch_count >= limit_batches:
                break
        
        num_batches = max(batch_count, 1)
        epoch_averages = {k: v / num_batches for k, v in running_totals.items()}
        self.last_epoch_metrics = epoch_averages
        
        return EpochMetrics(epoch_averages["loss_total"], epoch_averages)
    
    def adapt(
        self,
        target_loader: DataLoader,
        epochs: Optional[int] = None,
        save_path: Optional[str] = None,
        results_path: Optional[str] = None,
        verbose: bool = True,
        limit_batches: Optional[int] = None,
    ) -> Dict[str, List[float]]:
        """
        Executes multi-epoch adaptation loop, tracks convergence metrics, and persists checkpoints.
        
        Args:
            target_loader: DataLoader providing unlabeled target CSI samples
            epochs: Total epochs (defaults to config['epochs'] or 30)
            save_path: Checkpoint file destination (e.g. 'checkpoints/adapted_model.pt')
            results_path: JSON telemetry file destination (e.g. 'results/adaptation_history.json')
            verbose: Print per-epoch summary logs
            
        Returns:
            Dictionary mapping metric names to lists of per-epoch values.
        """
        total_epochs = epochs or int(self.config.get("epochs", 30))
        
        history: Dict[str, List[float]] = {
            "epoch": [],
            "loss_total": [],
            "loss_entropy": [],
            "loss_diversity": [],
            "loss_rotation": [],
            "mean_confidence": [],
            "active_classes_count": [],
            "occupancy_factor": [],
        }
        
        if verbose:
            print(f"\n=======================================================")
            print(f"  CAPA-Fi Adaptation Engine: Starting {total_epochs} Epochs  ")
            print(f"  Method: {self.method.upper()} | Device: {self.device}")
            print(f"  Category Filtering: {self.enable_category_filtering} | Occ Gating: {self.enable_occupancy}")
            print(f"=======================================================\n")
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=total_epochs, eta_min=1e-6
        )

        for ep in range(1, total_epochs + 1):
            if hasattr(self.mask_engine, "step_epoch"):
                current_temp = self.mask_engine.step_epoch(ep, total_epochs)
            else:
                current_temp = getattr(self.mask_engine, "tau_temp", 0.04)

            epoch_loss = self.adapt_epoch(target_loader, limit_batches=limit_batches)
            scheduler.step()
            metrics = epoch_loss.metrics
            
            history["epoch"].append(ep)
            for k in metrics:
                if k in history:
                    history[k].append(metrics[k])
            
            if verbose:
                current_lr = self.optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch [{ep:02d}/{total_epochs:02d}] "
                    f"Loss: {metrics['loss_total']:.4f} | "
                    f"Ent: {metrics['loss_entropy']:.4f} | "
                    f"Div: {metrics['loss_diversity']:.4f} | "
                    f"Rot: {metrics['loss_rotation']:.4f} | "
                    f"Conf: {metrics['mean_confidence']:.3f} | "
                    f"Active: {metrics['active_classes_count']:.1f} | "
                    f"Temp: {current_temp:.3f} | "
                    f"LR: {current_lr:.2e}"
                )
        
        # Save adapted checkpoint if path specified
        if save_path:
            save_file = Path(save_path)
            save_file.parent.mkdir(parents=True, exist_ok=True)
            self.save_checkpoint(str(save_file))
            
        # Export convergence telemetry to JSON
        if results_path:
            res_file = Path(results_path)
            res_file.parent.mkdir(parents=True, exist_ok=True)
            with open(res_file, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)
            if verbose:
                print(f"[Results saved] -> {res_file}")
                
        return history
    
    def save_checkpoint(self, path: str):
        """Persists model checkpoint in nested HARModel format when supported, else flat state_dict."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(self.model, "save_checkpoint") and callable(self.model.save_checkpoint):
            self.model.save_checkpoint(str(target_path))
        else:
            torch.save(self.model.state_dict(), str(target_path))
        print(f"[Checkpoint saved] -> {target_path}")
    
    def verify_classifier_frozen(self, state_before: dict) -> bool:
        """Verify g_θ weights haven't changed after adaptation."""
        for name, param in self.model.slot_head.named_parameters():
            if not torch.equal(param.data.cpu(), state_before[name].cpu()):
                print(f"[FAIL] Classifier param '{name}' changed!")
                return False
        print("[PASS] Classifier weights are bitwise identical.")
        return True
    
    # Contract helpers matching ARCHITECTURE_SPEC.md interface
    def compute_sample_confidence(self, probs: torch.Tensor) -> torch.Tensor:
        """Compute sample confidence score w_i given probability tensor."""
        return compute_sample_confidence(probs, tau_conf=self.tau_conf)

    def compute_category_mask(
        self, batch_probs: torch.Tensor, w_i: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute category dynamic mask γ_k given batch probabilities."""
        if w_i is None:
            w_i = self.compute_sample_confidence(batch_probs)
        return self.mask_engine.update_and_compute(batch_probs, w_i, tau_conf=self.tau_conf)


# Alias conforming directly to ARCHITECTURE_SPEC.md software contracts
CAPAFiAdaptationEngine = TargetAdaptationTrainer
