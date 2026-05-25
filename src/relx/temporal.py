"""Trainable temporal motion engine — the core of RELX student model."""

import torch
import torch.nn as nn
import math
from typing import Optional


class TemporalAttentionBlock(nn.Module):
    """
    Single temporal attention block.
    Operates across the frame dimension (T) with positional encoding.
    """

    def __init__(
        self,
        latent_dim: int = 768,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_heads = num_heads
        self.head_dim = latent_dim // num_heads

        # Norm + Attention + Norm + MLP
        self.norm1 = nn.LayerNorm(latent_dim)
        self.attn = nn.MultiheadAttention(
            latent_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(latent_dim)
        mlp_hidden = int(latent_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, latent_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D] latent tensor across T frames
        Returns:
            [B, T, D] attended tensor
        """
        # Self-attention across temporal dimension
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + h

        h = self.norm2(x)
        h = self.mlp(h)
        x = x + h

        return x


class TemporalMotionEngine(nn.Module):
    """
    Trainable temporal motion engine.
    Takes a single image latent + motion vector → synthesizes T frame latents.

    Architecture: motion injection → 3× TemporalAttentionBlocks → frame output
    """

    def __init__(
        self,
        latent_dim: int = 768,
        motion_dim: int = 12,
        num_temporal_blocks: int = 3,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        num_frames: int = 8,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.motion_dim = motion_dim
        self.num_frames = num_frames

        # Motion injection: project motion vector to same dimension as latent
        self.motion_proj = nn.Sequential(
            nn.Linear(motion_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

        # Temporal blocks (the trainable core)
        self.temporal_blocks = nn.ModuleList([
            TemporalAttentionBlock(
                latent_dim=latent_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
            )
            for _ in range(num_temporal_blocks)
        ])

        # Frame synthesis head: produce per-frame residuals
        self.frame_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, num_frames * latent_dim),
        )

        # Learnable initial frame query
        self.frame_query = nn.Parameter(torch.randn(1, num_frames, latent_dim))

    def forward(
        self,
        image_latent: torch.Tensor,
        motion_vector: torch.Tensor,
    ) -> torch.Tensor:
        """
        Synthesize T frame latents from a single image latent + motion.

        Args:
            image_latent: [B, D] single image latent from CLIP encoder
            motion_vector: [B, 12] encoded Ken Burns motion parameters

        Returns:
            frame_latents: [B, T, D] tensor of T frame latent representations
        """
        B = image_latent.shape[0]

        # Inject motion into image latent
        motion_injection = self.motion_proj(motion_vector)  # [B, D]
        base = image_latent + motion_injection  # [B, D]

        # Expand base latent to T frames
        frame_latents = base.unsqueeze(1).expand(-1, self.num_frames, -1)  # [B, T, D]

        # Add learnable frame query
        frame_latents = frame_latents + self.frame_query  # [B, T, D]

        # Pass through temporal attention blocks
        for block in self.temporal_blocks:
            frame_latents = block(frame_latents)

        # Synthesize per-frame residuals
        residuals = self.frame_head(frame_latents)  # [B, T, D]
        frame_latents = frame_latents + residuals

        return frame_latents


class MotionConditionedTemporalEngine(nn.Module):
    """
    Alternative architecture: cross-attention style motion injection.
    Uses motion vector as a conditioning signal across all temporal blocks.
    """

    def __init__(
        self,
        latent_dim: int = 768,
        motion_dim: int = 12,
        num_temporal_blocks: int = 3,
        num_heads: int = 8,
    ):
        super().__init__()
        self.latent_dim = latent_dim

        # Motion encoder (produce K/V for cross-attention)
        self.motion_kv_proj = nn.Linear(motion_dim, 2 * latent_dim)

        # Temporal blocks with motion cross-attention
        self.temporal_blocks = nn.ModuleList([
            TemporalCrossAttentionBlock(
                latent_dim=latent_dim,
                num_heads=num_heads,
            )
            for _ in range(num_temporal_blocks)
        ])

    def forward(self, image_latent: torch.Tensor, motion_vector: torch.Tensor) -> torch.Tensor:
        # Motion key/value projections
        motion_kv = self.motion_kv_proj(motion_vector)  # [B, 2D]
        motion_k, motion_v = motion_kv.chunk(2, dim=-1)  # each [B, D]

        # Expand to T frames
        T = 8
        image_latent = image_latent.unsqueeze(1).expand(-1, T, -1)  # [B, T, D]
        motion_k = motion_k.unsqueeze(1).expand(-1, T, -1)  # [B, T, D]
        motion_v = motion_v.unsqueeze(1).expand(-1, T, -1)  # [B, T, D]

        for block in self.temporal_blocks:
            image_latent = block(image_latent, motion_k, motion_v)

        return image_latent


class TemporalCrossAttentionBlock(nn.Module):
    """Temporal block with motion cross-attention."""

    def __init__(self, latent_dim: int = 768, num_heads: int = 8):
        super().__init__()
        self.norm = nn.LayerNorm(latent_dim)
        self.attn = nn.MultiheadAttention(latent_dim, num_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 4),
            nn.GELU(),
            nn.Linear(latent_dim * 4, latent_dim),
        )

    def forward(self, x: torch.Tensor, motion_k: torch.Tensor, motion_v: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h, _ = self.attn(h, motion_k, motion_v, need_weights=False)
        x = x + h
        x = x + self.mlp(x)
        return x