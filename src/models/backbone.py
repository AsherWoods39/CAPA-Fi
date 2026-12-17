"""
CAPA-Fi: Spatial-Temporal Feature Encoder Backbone

Architecture:
    CSI [B, 3, 3000, 30]
      -> 3 x CNN2D blocks (conv -> batchnorm -> ReLU -> maxpool2d)
      -> reshape [B, 128, 375, 3] -> [B, 375, 384]
      -> 2-layer bidirectional LSTM (hidden=128 -> 256)
      -> [mean_pool, max_pool] across time [B, 512] -> Linear(512, 256) + LayerNorm + GELU
      -> z = [B, 256]
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn


class CNN2DBlock(nn.Module):
    """Single CNN2D block: Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d(2,2)."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        return x


class SpatialTemporalBackbone(nn.Module):
    """
    Full spatial-temporal backbone: CNN2D feature extractor + BiLSTM temporal encoder.
    Maps CSI input [B, C, T, S] -> latent embedding z [B, 256].
    """

    def __init__(
        self,
        in_channels: int = 3,
        subcarriers: int = 30,
        spatial_channels: Optional[List[int]] = None,
        temporal_hidden_dim: int = 128,
        temporal_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()

        if spatial_channels is None:
            spatial_channels = [32, 64, 128]

        # --- CNN2D spatial feature extraction ---
        self.cnn_blocks = nn.ModuleList()
        ch_in = in_channels
        rem_subcarriers = subcarriers
        for ch_out in spatial_channels:
            self.cnn_blocks.append(CNN2DBlock(ch_in, ch_out, dropout=dropout))
            ch_in = ch_out
            rem_subcarriers = rem_subcarriers // 2

        self.final_cnn_channels = spatial_channels[-1]
        lstm_input_size = self.final_cnn_channels * max(1, rem_subcarriers)

        # --- BiLSTM temporal encoding ---
        self.temporal_hidden_dim = temporal_hidden_dim
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=temporal_hidden_dim,
            num_layers=temporal_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if temporal_layers > 1 else 0.0,
        )

        # Output dimension: hidden_dim x 2 (bidirectional) = 256
        self.latent_dim = temporal_hidden_dim * 2

        # Preserve both sustained states (mean) and transient peaks (max) across T=375
        self.temporal_proj = nn.Sequential(
            nn.Linear(self.latent_dim * 2, self.latent_dim),
            nn.LayerNorm(self.latent_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.cnn_blocks:
            x = block(x)

        B, C, T, S = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, C * S)

        lstm_out, _ = self.lstm(x)  # [B, T, 256]

        z_mean = lstm_out.mean(dim=1)        # [B, 256]
        z_max = lstm_out.amax(dim=1)         # [B, 256]
        z = self.temporal_proj(torch.cat([z_mean, z_max], dim=-1))  # [B, 256]
        return z

    @classmethod
    def from_config(cls, config: Dict) -> "SpatialTemporalBackbone":
        model_cfg = config.get("model", {})
        data_cfg = config.get("data", {})

        return cls(
            in_channels=data_cfg.get("channels_C", 3),
            subcarriers=data_cfg.get("subcarriers_S", 30),
            spatial_channels=model_cfg.get("spatial_channels", [32, 64, 128]),
            temporal_hidden_dim=model_cfg.get("temporal_hidden_dim", 128),
            temporal_layers=model_cfg.get("temporal_layers", 2),
            dropout=model_cfg.get("dropout", 0.2),
        )