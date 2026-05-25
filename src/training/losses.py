"""LPIPS + MSE temporal loss for RELX knowledge distillation."""

import torch
import torch.nn as nn
import lpips


class LPIPSLoss(nn.Module):
    """
    Learned Perceptual Image Patch Similarity loss.
    Measures perceptual similarity between student and teacher frame outputs.
    """

    def __init__(self, net: str = "vgg", device: str = "cuda"):
        super().__init__()
        self.loss_fn = lpips.LPIPS(net=net).to(device)
        self.device = device

    def forward(self, pred_frames: torch.Tensor, target_frames: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_frames: [B, T, 3, H, W] student output
            target_frames: [B, T, 3, H, W] teacher output

        Returns:
            scalar LPIPS loss (lower is better)
        """
        B, T = pred_frames.shape[:2]
        total_loss = 0.0

        for t in range(T):
            # Per-frame LPIPS
            pred = pred_frames[:, t]  # [B, 3, H, W]
            target = target_frames[:, t]

            # Normalize to [-1, 1] range expected by LPIPS
            pred_norm = pred * 2.0 - 1.0
            target_norm = target * 2.0 - 1.0

            loss = self.loss_fn(pred_norm, target_norm)
            total_loss += loss

        return total_loss / T


class TemporalConsistencyLoss(nn.Module):
    """
    Penalizes jerky motion between consecutive frames.
    Encourages smooth, continuous camera movement.
    """

    def __init__(self):
        super().__init__()

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Args:
            frames: [B, T, 3, H, W]

        Returns:
            scalar consistency loss
        """
        B, T = frames.shape[:2]
        # Compute frame-to-frame difference
        diffs = torch.abs(frames[:, 1:] - frames[:, :-1])  # [B, T-1, 3, H, W]
        return diffs.mean()


class MSEFrameLoss(nn.Module):
    """Standard MSE loss on pixel values for fast convergence."""

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, pred_frames: torch.Tensor, target_frames: torch.Tensor) -> torch.Tensor:
        return self.mse(pred_frames, target_frames)


class CombinedDistillationLoss(nn.Module):
    """
    Combined loss: LPIPS (perceptual) + MSE (pixel) + Temporal consistency.
    Weighted combination for optimal student training.
    """

    def __init__(
        self,
        lpips_weight: float = 1.0,
        mse_weight: float = 0.5,
        temporal_weight: float = 0.1,
        device: str = "cuda",
    ):
        super().__init__()
        self.lpips = LPIPSLoss(device=device)
        self.mse = MSEFrameLoss()
        self.temporal = TemporalConsistencyLoss()
        self.lpips_weight = lpips_weight
        self.mse_weight = mse_weight
        self.temporal_weight = temporal_weight

    def forward(
        self,
        pred_frames: torch.Tensor,
        target_frames: torch.Tensor,
    ) -> torch.Tensor:
        loss_lpips = self.lpips(pred_frames, target_frames)
        loss_mse = self.mse(pred_frames, target_frames)
        loss_temporal = self.temporal(pred_frames)
        return (
            self.lpips_weight * loss_lpips
            + self.mse_weight * loss_mse
            + self.temporal_weight * loss_temporal
        )