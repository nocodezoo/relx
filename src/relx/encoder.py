"""Frozen CLIP visual encoder — encodes property images into latent space."""

import torch
import torch.nn as nn
from typing import Optional


class FrozenCLIPEncoder(nn.Module):
    """
    Frozen CLIP-ViT-L/14 visual encoder.
    Encodes property images into semantic latent representations.
    No gradients updated during training.
    """

    def __init__(
        self,
        model_name: str = "ViT-L/14",
        pretrained: str = "openai",
        freeze: bool = True,
    ):
        super().__init__()
        # Lazy import to avoid hard dependency at import time
        import open_clip

        self.model_name = model_name
        self.pretrained = pretrained

        # Load pretrained CLIP
        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
        )
        self.clip_model.eval()

        if freeze:
            for p in self.clip_model.parameters():
                p.requires_grad = False

        # Feature dimension
        self.feature_dim = self.clip_model.visual.output_dim  # 768 for ViT-L

    def forward(
        self,
        images: torch.Tensor,
        normalize: bool = True,
    ) -> torch.Tensor:
        """
        Encode images to CLIP visual features.

        Args:
            images: [B, 3, H, W] tensor, preprocessed via CLIP transforms
            normalize: whether to L2-normalize output features

        Returns:
            features: [B, D] CLIP visual embeddings
        """
        # Ensure no gradients flow through CLIP
        with torch.no_grad():
            features = self.clip_model.encode_image(images)
            if normalize:
                features = features / features.norm(dim=-1, keepdim=True)
        return features

    @property
    def output_dim(self) -> int:
        return self.feature_dim

    def to(self, *args, **kwargs):
        """Override .to() to keep parameters frozen."""
        super().to(*args, **kwargs)
        if hasattr(self, 'clip_model'):
            self.clip_model.eval()
            for p in self.clip_model.parameters():
                p.requires_grad = False
        return self