import torch
import torch.nn.functional as F

def compute_probs(logits: torch.Tensor) -> torch.Tensor:
    """
    logits: (B, M, K+1)  raw pre-softmax scores
    returns: (B, M, K+1) probabilities in [0, 1], summing to 1 along last dim
    """
    probs = F.softmax(logits, dim=-1)
    probs = torch.clamp(probs, min=1e-7, max=1.0 - 1e-7)
    return probs

def compute_sample_confidence(probs: torch.Tensor, tau_conf: float = 0.65) -> torch.Tensor:
    """
    probs: (B, M, K+1)
    returns: w_i of shape (B,) — active-slot-aligned confidence score per sample, in [0, 1]

    Measures normalized certainty over active activity classes (1..K) weighted by each
    slot's occupancy probability p_act = 1 - p(NO_PERSON), so multi-user samples are
    not penalized relative to empty-room samples.
    """
    num_classes = probs.shape[-1]
    if num_classes <= 1:
        return torch.ones(probs.shape[0], device=probs.device, dtype=probs.dtype)

    act_probs = probs[:, :, 1:]  # (B, M, K)
    p_act = act_probs.sum(dim=-1)  # (B, M)

    # Conditional activity distribution per slot over active classes 1..K
    act_cond = act_probs / (p_act.unsqueeze(-1) + 1e-8)
    act_cond = torch.clamp(act_cond, min=1e-7, max=1.0)

    K = act_probs.shape[-1]
    log_K = torch.log(torch.tensor(float(max(K, 2)), device=probs.device, dtype=probs.dtype))
    act_entropy = -(act_cond * torch.log(act_cond)).sum(dim=-1)
    c_act = torch.clamp(1.0 - act_entropy / log_K, min=0.0, max=1.0)  # (B, M)

    # Occupancy-weighted certainty across slots so empty slots neither dominate nor penalize
    w_i = (p_act * c_act).sum(dim=-1) / (p_act.sum(dim=-1) + 1e-8)
    w_i = torch.clamp(w_i, min=0.0, max=1.0)
    return w_i

def compute_occupancy(probs: torch.Tensor) -> torch.Tensor:
    """
    probs: (B, M, K+1)
    returns: p_occ of shape (B,) in [0, 1]
    
    Class 0 = "No-Person". p_occ = 1 - average background prob.
    p_occ ~ 0 → empty room. p_occ ~ 1 → room is fully occupied.
    """
    # p_bg = P[:,:,0]
    p_bg = probs[:, :, 0]           # (B, M)
    # p_occ = 1.0 − (1/M) ∑ (m=1 -> m=M) P[:, m, 0]) 
    p_occ = 1.0 - p_bg.mean(dim=-1) # (B,)
    return p_occ

import math
import numpy as np
import torch.nn as nn
from typing import Optional


class CategoryMaskEngine(nn.Module):
    def __init__(
        self,
        num_classes: int = 7,
        tau_conf: float = 0.15,
        momentum: float = 0.9,
        tau_thresh: float = 0.05,
        tau_temp: float = 0.04,
        tau_temp_end: float = 0.015,
        **kwargs,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.tau_conf = tau_conf
        self.momentum = kwargs.get("beta", momentum)
        self.tau_thresh = float(kwargs.get("tau_thresh", tau_thresh))
        self.tau_temp = float(kwargs.get("tau_temp", tau_temp))
        self.tau_temp_start = float(kwargs.get("tau_temp_start", self.tau_temp))
        self.tau_temp_end = float(kwargs.get("tau_temp_end", tau_temp_end))
        # Initialize EMA running class presence means to uniform activity prior
        # Activity classes 1..K start at 1/(K), background class 0 starts at 1.0
        initial_mu = torch.full((num_classes,), 1.0 / max(1, num_classes - 1), dtype=torch.float32)
        initial_mu[0] = 1.0
        self.register_buffer("mu", initial_mu)

    def set_temperature(self, tau_temp: float) -> None:
        """Manually overrides current sigmoid temperature."""
        self.tau_temp = float(tau_temp)

    def step_epoch(self, epoch: int, total_epochs: int) -> float:
        """
        Dynamically anneals sigmoid temperature tau_temp over training epochs
        from tau_temp_start (0.04) down to tau_temp_end (0.015) using cosine decay.
        Sharpening class selection as target predictions cluster and become confident.
        """
        if total_epochs <= 1:
            return self.tau_temp
        progress = float(epoch - 1) / float(max(1, total_epochs - 1))
        cosine_decay = 0.5 * (1.0 + np.cos(np.pi * progress))
        self.tau_temp = self.tau_temp_end + (self.tau_temp_start - self.tau_temp_end) * cosine_decay
        return self.tau_temp

    @torch.no_grad()
    def _update_ema_from_act_probs(self, act_probs: torch.Tensor, threshold: float) -> None:
        """
        Update EMA class presence vector (mu) via soft occupancy-weighted probability averaging.

        Args:
            act_probs: Active class probabilities of shape [B, M, K].
            threshold: tau_conf cutoff gating per-slot occupancy probability p_act.
        """
        p_act = act_probs.sum(dim=-1)  # [B, M]
        occ_mask = p_act >= threshold  # [B, M] — tau_conf gates slot occupancy probability p_act

        if occ_mask.any():
            soft_sum = act_probs[occ_mask].sum(dim=0)  # [K]
            denom = soft_sum.sum()
            if denom > 1e-8:
                norm_act = (soft_sum / denom).to(device=self.mu.device, dtype=self.mu.dtype)
                if self.num_classes == act_probs.shape[-1] + 1:
                    freqs = torch.empty_like(self.mu)
                    freqs[0] = 1.0
                    freqs[1:] = norm_act
                else:
                    freqs = norm_act[:self.num_classes]
                self.mu = self.momentum * self.mu + (1.0 - self.momentum) * freqs

    @torch.no_grad()
    def update_mask(self, logits: torch.Tensor):
        """
        Update category presence mask gamma_k using logits [B, M, K+1].
        tau_conf gates slot occupancy probability p_act = sum_{k=1..K} p_k.
        """
        if self.mu.device != logits.device:
            self.mu = self.mu.to(logits.device)

        # logits shape: [B, M, K+1]
        probs = F.softmax(logits, dim=-1)  # [B, M, K+1]

        # Extract active activity probabilities (Classes 1..K); tau_conf gates occupancy p_act
        act_probs = probs[:, :, 1:]  # [B, M, K]
        max_act_probs = act_probs.max(dim=-1)[0]  # [B, M]
        self._update_ema_from_act_probs(act_probs, self.tau_conf)

        # Compute dynamic category filtering gamma_k
        # Class 0 (NO_PERSON) is always retained (gamma_0 = 1.0)
        gamma = torch.ones_like(self.mu, device=logits.device)
        # Soft continuous sigmoidal gating: sigma((mu_k - tau_thresh) / tau_temp)
        # Prevents hard step extinction of minority target activities
        if self.num_classes == 7:
            scaled = (self.mu[1:] - self.tau_thresh) / max(self.tau_temp, 1e-4)
            gamma[1:] = torch.sigmoid(scaled)
        else:
            scaled = (self.mu - self.tau_thresh) / max(self.tau_temp, 1e-4)
            gamma = torch.sigmoid(scaled)
        return gamma, max_act_probs.mean()

    @torch.no_grad()
    def update_and_compute(
        self,
        probs: torch.Tensor,
        w_i: Optional[torch.Tensor] = None,
        tau_conf: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Update EMA class presence and compute gamma_k from probabilities [B, M, K+1].
        tau_conf gates slot occupancy probability p_act = sum_{k=1..K} p_k.
        """
        if self.mu.device != probs.device:
            self.mu = self.mu.to(probs.device)

        threshold = tau_conf if tau_conf is not None else self.tau_conf
        act_probs = probs[:, :, 1:] if probs.shape[-1] > 1 else probs
        self._update_ema_from_act_probs(act_probs, threshold)

        gamma = torch.ones_like(self.mu, device=probs.device)
        if self.num_classes == 7:
            scaled = (self.mu[1:] - self.tau_thresh) / max(self.tau_temp, 1e-4)
            gamma[1:] = torch.sigmoid(scaled)
        else:
            scaled = (self.mu - self.tau_thresh) / max(self.tau_temp, 1e-4)
            gamma = torch.sigmoid(scaled)
        return gamma


def compute_weights_and_masks(
    logits: torch.Tensor,
    mask_engine: CategoryMaskEngine,
    tau_conf: float = 0.65,
) -> tuple:
    """
    Main entry point for the masking module.
    
    Args:
        logits: (B, M, K+1) — raw classifier output
        mask_engine: stateful CategoryMaskEngine instance
        tau_conf: occupancy probability cutoff (p_act >= tau_conf) for EMA mask updates
    
    Returns:
        (w_i, gamma_k, p_occ)
        - w_i: (B,) sample confidence weights
        - gamma_k: (K,) category presence mask
        - p_occ: (B,) occupancy factors
    """
    probs = compute_probs(logits)
    w_i = compute_sample_confidence(probs, tau_conf)
    p_occ = compute_occupancy(probs)
    gamma_k = mask_engine.update_and_compute(probs, w_i, tau_conf)
    return w_i, gamma_k, p_occ