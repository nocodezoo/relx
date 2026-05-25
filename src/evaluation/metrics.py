"""Evaluation metrics for RELX — LPIPS, PSNR, SSIM benchmarking."""

from typing import Optional
import torch
import numpy as np
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarity
import lpips


class RELXMetrics:
    """
    Comprehensive metrics for evaluating RELX Ken Burns generation quality.
    """

    def __init__(
        self,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        net: str = "vgg",
    ):
        self.device = device
        self.lpips_loss = lpips.LPIPS(net=net).to(device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
        self.ssim = StructuralSimilarity(data_range=1.0).to(device)

    def compute(
        self,
        pred_frames: torch.Tensor,
        target_frames: torch.Tensor,
        reduce: bool = True,
    ) -> dict:
        """
        Compute all metrics between predicted and target frames.

        Args:
            pred_frames: [B, T, 3, H, W] student output
            target_frames: [B, T, 3, H, W] teacher reference
            reduce: if True, return scalar means; else return per-frame values

        Returns:
            dict with lpips, psnr, ssim per-frame or aggregated
        """
        B, T = pred_frames.shape[:2]

        lpips_scores = []
        psnr_scores = []
        ssim_scores = []

        for t in range(T):
            pred = pred_frames[:, t]  # [B, 3, H, W]
            target = target_frames[:, t]

            # LPIPS (normalize to [-1, 1])
            pred_norm = pred * 2.0 - 1.0
            target_norm = target * 2.0 - 1.0
            lpips_t = self.lpips_loss(pred_norm, target_norm)  # [B]
            lpips_scores.append(lpips_t)

            # PSNR
            psnr_t = self.psnr(pred, target)  # scalar
            psnr_scores.append(psnr_t)

            # SSIM
            ssim_t = self.ssim(pred, target)  # [B]
            ssim_scores.append(ssim_t)

        # Aggregate
        lpips_tensor = torch.stack(lpips_scores).mean()  # scalar
        psnr_tensor = torch.stack(psnr_scores).mean()
        ssim_tensor = torch.stack(ssim_scores).mean()

        if reduce:
            return {
                "lpips": lpips_tensor.item(),
                "psnr": psnr_tensor.item(),
                "ssim": ssim_tensor.item(),
            }

        return {
            "lpips_per_frame": [s.item() for s in lpips_scores],
            "psnr_per_frame": [s.item() for s in psnr_scores],
            "ssim_per_frame": [s.item() for s in ssim_scores],
        }

    def compute_temporal_consistency(
        self,
        frames: torch.Tensor,
    ) -> float:
        """
        Measure temporal smoothness — low values indicate smooth motion.
        """
        B, T = frames.shape[:2]
        # Frame-to-frame differences
        diffs = torch.abs(frames[:, 1:] - frames[:, :-1])
        return diffs.mean().item()

    def benchmark(
        self,
        model,
        dataset,
        num_samples: int = 100,
        motion_sampler=None,
    ) -> dict:
        """
        Run full benchmark on a dataset.

        Returns:
            dict with aggregate statistics
        """
        model.eval()
        all_metrics = []
        temporal_scores = []

        with torch.no_grad():
            for i in range(min(num_samples, len(dataset))):
                item = dataset[i]
                image = item["image"].unsqueeze(0).to(self.device)
                motion = item["motion"]

                # Get prediction
                output = model(image, motion)
                pred_frames = output.video_frames

                # Get target
                target_frames = item.get("target_frames", None)
                if target_frames is None:
                    continue

                target_frames = target_frames.unsqueeze(0).to(self.device)

                # Compute metrics
                metrics = self.compute(pred_frames, target_frames, reduce=True)
                all_metrics.append(metrics)

                # Temporal consistency
                tc = self.compute_temporal_consistency(pred_frames)
                temporal_scores.append(tc)

        # Aggregate
        lpips_vals = [m["lpips"] for m in all_metrics]
        psnr_vals = [m["psnr"] for m in all_metrics]
        ssim_vals = [m["ssim"] for m in all_metrics]

        return {
            "lpips": {
                "mean": np.mean(lpips_vals),
                "std": np.std(lpips_vals),
                "min": np.min(lpips_vals),
                "max": np.max(lpips_vals),
            },
            "psnr": {
                "mean": np.mean(psnr_vals),
                "std": np.std(psnr_vals),
                "min": np.min(psnr_vals),
                "max": np.max(psnr_vals),
            },
            "ssim": {
                "mean": np.mean(ssim_vals),
                "std": np.std(ssim_vals),
                "min": np.min(ssim_vals),
                "max": np.max(ssim_vals),
            },
            "temporal_consistency": {
                "mean": np.mean(temporal_scores),
                "std": np.std(temporal_scores),
            },
        }