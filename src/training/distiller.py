"""Knowledge distillation orchestrator — coordinates teacher/student training."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional
import time
from pathlib import Path

from .student import RELXStudent
from .teacher import TeacherModel
from .losses import CombinedDistillationLoss


class Distiller:
    """
    Orchestrates knowledge distillation from LTX teacher to RELX student.
    """

    def __init__(
        self,
        student: RELXStudent,
        teacher: TeacherModel,
        loss_fn: CombinedDistillationLoss,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        checkpoint_dir: str = "./checkpoints",
    ):
        self.student = student.to(device)
        self.teacher = teacher.to(device)
        self.loss_fn = loss_fn.to(device)
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_loss = float("inf")

    @torch.no_grad()
    def generate_teacher_outputs(
        self,
        images: torch.Tensor,
        motions: list,
        num_frames: int = 8,
    ) -> torch.Tensor:
        """
        Generate teacher outputs for a batch using LTX.
        Teacher runs in eval mode, no gradient computation.
        """
        teacher_outputs = []
        for i in range(len(images)):
            img = images[i]  # [3, H, W]
            mot = motions[i]
            # Convert tensor to PIL for teacher
            from PIL import Image
            img_pil = Image.fromarray(
                (img.cpu().permute(1, 2, 0).numpy() * 255).astype("uint8")
            )
            frames = self.teacher.generate(
                img_pil, mot, num_frames=num_frames
            )
            teacher_outputs.append(frames)

        return torch.stack(teacher_outputs)  # [B, T, 3, H, W]

    def train_step(
        self,
        batch: dict,
        generate_labels: bool = True,
    ) -> dict:
        """
        Single training step.

        Args:
            batch: dict with 'image', 'motion', optionally 'target_frames'
            generate_labels: if True, generate teacher outputs on-the-fly

        Returns:
            dict with loss breakdown and metrics
        """
        images = batch["image"].to(self.device)
        motions = batch["motion"]

        # Get teacher outputs (generate or use cached)
        if generate_labels:
            target_frames = self.generate_teacher_outputs(images, motions)
        else:
            target_frames = batch["target_frames"].to(self.device)

        # Student forward pass
        output = self.student(images, motions, target_frames=target_frames)
        pred_frames = output["pred_frames"]

        # Compute loss
        loss = self.loss_fn(pred_frames, target_frames)

        # Backward pass
        self.student.zero_grad()
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.student.parameters(), max_norm=1.0)

        return {
            "loss": loss.item(),
            "pred_frames": pred_frames,
            "target_frames": target_frames,
        }

    def checkpoint(self, path: Optional[str] = None):
        """Save student checkpoint."""
        if path is None:
            path = self.checkpoint_dir / f"relx-step-{self.global_step}.pt"

        torch.save({
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "best_loss": self.best_loss,
            "temporal_state_dict": self.student.get_temporal_state_dict(),
        }, path)
        print(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str):
        """Load student checkpoint."""
        ckpt = torch.load(path, map_location=self.device)
        self.student.model.temporal_engine.load_state_dict(
            ckpt["temporal_state_dict"], strict=False
        )
        self.current_epoch = ckpt["epoch"]
        self.global_step = ckpt["global_step"]
        self.best_loss = ckpt["best_loss"]
        print(f"Checkpoint loaded from {path}")