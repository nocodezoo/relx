"""RELX student model — trainable temporal engine wrapper."""

import torch
import torch.nn as nn
from typing import Optional

from ..relx.architecture import RELXModel
from ..relx.motion import KenBurnsMotion


class RELXStudent(nn.Module):
    """
    RELX student model wrapper.
    Wraps the full RELXModel but only trains the temporal engine.
    CLIP encoder and VAE remain frozen.
    """

    def __init__(self, model: RELXModel):
        super().__init__()
        self.model = model

        # Freeze non-trainable components
        self.model.freeze_encoder()
        self.model.freeze_vae()

    def forward(
        self,
        images: torch.Tensor,
        motions: list[KenBurnsMotion],
        target_frames: Optional[torch.Tensor] = None,
    ):
        """
        Forward pass returning frame predictions.

        Args:
            images: [B, 3, H, W] property images
            motions: list of KenBurnsMotion
            target_frames: [B, T, 3, H, W] teacher outputs (optional, for loss computation)

        Returns:
            dict with predicted frames and optional loss
        """
        # Run RELX
        outputs = []
        for i, motion in enumerate(motions):
            img = images[i:i+1]
            out = self.model(img, motion, return_latents=False)
            outputs.append(out.video_frames)

        pred_frames = torch.cat(outputs, dim=0)  # [B, T, 3, H, W]

        result = {"pred_frames": pred_frames}

        if target_frames is not None:
            result["target_frames"] = target_frames

        return result

    def trainable_parameters(self) -> int:
        return self.model.temporal_engine.trainable_parameters()

    def get_temporal_state_dict(self) -> dict:
        """Get only the trainable temporal engine weights."""
        return {
            k.replace("model.", ""): v
            for k, v in self.model.state_dict().items()
            if "temporal" in k
        }