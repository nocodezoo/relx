"""RELX full model — combines encoder + temporal + VAE into inference pipeline."""

import torch
import torch.nn as nn
from typing import Optional, Union
from dataclasses import dataclass

from .encoder import FrozenCLIPEncoder
from .temporal import TemporalMotionEngine
from .vae import QuantizedVAE
from .motion import KenBurnsMotion, motion_to_vector


@dataclass
class RELXOutput:
    """Output container for RELX inference."""
    video_frames: torch.Tensor  # [B, T, 3, H, W] decoded RGB frames
    latent_frames: torch.Tensor  # [B, T, 4, H//8, W//8] latent frames
    motion: KenBurnsMotion


class RELXModel(nn.Module):
    """
    Full RELX model: frozen CLIP encoder + trainable temporal engine + quantized VAE.

    Usage:
        model = RELXModel()
        output = model(image, motion)
    """

    def __init__(
        self,
        clip_model: str = "ViT-L/14",
        clip_pretrained: str = "openai",
        vae_model: str = "stabilityai/sd-vae-ft-mse",
        latent_dim: int = 768,
        motion_dim: int = 12,
        num_temporal_blocks: int = 3,
        num_heads: int = 8,
        num_frames: int = 8,
        vae_quantization: str = "int8",
    ):
        super().__init__()

        # Frozen components
        self.clip_encoder = FrozenCLIPEncoder(
            model_name=clip_model,
            pretrained=clip_pretrained,
            freeze=True,
        )

        self.vae = QuantizedVAE(
            vae_model_name=vae_model,
            quantization=vae_quantization,
        )

        # Trainable component
        self.temporal_engine = TemporalMotionEngine(
            latent_dim=latent_dim,
            motion_dim=motion_dim,
            num_temporal_blocks=num_temporal_blocks,
            num_heads=num_heads,
            num_frames=num_frames,
        )

        self.latent_dim = latent_dim
        self.num_frames = num_frames

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Encode property image to CLIP latent."""
        return self.clip_encoder(images, normalize=True)

    def forward(
        self,
        images: torch.Tensor,
        motion: KenBurnsMotion,
        return_latents: bool = False,
    ) -> RELXOutput:
        """
        Full RELX inference pipeline.

        Args:
            images: [B, 3, H, W] property images (preprocessed via CLIP)
            motion: KenBurnsMotion defining camera motion
            return_latents: whether to include latent frames in output

        Returns:
            RELXOutput with decoded video frames and optional latents
        """
        # Step 1: Encode image to latent via frozen CLIP
        image_latent = self.encode_image(images)  # [B, D]

        # Step 2: Convert motion to feature vector
        motion_vec = torch.stack([
            torch.tensor(motion_to_vector(m), device=image_latent.device, dtype=image_latent.dtype)
            for m in ([motion] if isinstance(motion, KenBurnsMotion) else motion)
        ])  # [B, 12]

        # Handle single image case for batch processing
        if image_latent.dim() == 2:
            image_latent = image_latent.unsqueeze(0)
        if motion_vec.dim() == 1:
            motion_vec = motion_vec.unsqueeze(0)

        # Duplicate for each frame if needed
        B = image_latent.shape[0]

        # Step 3: Generate frame latents via temporal engine
        frame_latents = self.temporal_engine(image_latent, motion_vec)  # [B, T, D]

        # Step 4: Decode frame latents to images via VAE
        # Reshape: [B, T, D] → [B*T, D] then decode in batches
        BT, C, H, W = frame_latents.shape[0], frame_latents.shape[1], 64, 64  # latent spatial size

        # Project temporal features back to latent spatial dimensions
        frame_latents_4d = frame_latents.reshape(B, self.num_frames, self.latent_dim, 1, 1)
        # Note: VAE expects [B, 4, H//8, W//8] — need spatial reshape
        # For now, decode each frame independently (can be optimized)
        decoded_frames = []
        for t in range(self.num_frames):
            # Use spatial broadcast: expand [B, D] to [B, D, 1, 1] then conv to spatial
            frame = frame_latents[:, t]  # [B, D]
            # Decode frame through VAE
            # Re-encode image to latent spatial, then apply temporal residual
            image_latent_spatial = self.vae.encode(images)  # [B, 4, H//8, W//8]
            # Scale up latent dim to VAE latent dim (4 channels)
            frame_4d = frame.reshape(B, self.latent_dim, 1, 1).expand(-1, -1, 8, 8)
            # Combine image spatial latent + temporal motion
            combined = image_latent_spatial + 0.1 * frame_4d  # weak injection
            decoded = self.vae.decode(combined)
            decoded_frames.append(decoded)

        video_frames = torch.stack(decoded_frames, dim=1)  # [B, T, 3, H, W]

        output = RELXOutput(
            video_frames=video_frames,
            latent_frames=frame_latents if return_latents else torch.zeros(1),
            motion=motion,
        )
        return output

    def trainable_parameters(self) -> int:
        """Return count of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_encoder(self):
        """Ensure CLIP encoder stays frozen."""
        for p in self.clip_encoder.parameters():
            p.requires_grad = False

    def freeze_vae(self):
        """Ensure VAE stays frozen."""
        for p in self.vae.parameters():
            p.requires_grad = False


def count_parameters(model: nn.Module) -> dict:
    """Count total vs trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
        "trainable_pct": trainable / total * 100,
    }