"""Training loop for RELX student model."""

import torch
from torch.utils.data import DataLoader
from typing import Optional
import time
from pathlib import Path
from tqdm import tqdm

from .distiller import Distiller
from ..relx.motion import sample_random_motion


class Trainer:
    """
    High-level training loop manager.
    Handles epoch management, logging, checkpointing, and early stopping.
    """

    def __init__(
        self,
        distiller: Distiller,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        num_epochs: int = 50,
        log_every: int = 10,
        checkpoint_every: int = 500,
        validate_every: int = 1,
        early_stop_patience: int = 10,
        gradient_accumulation_steps: int = 1,
    ):
        self.distiller = distiller
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_epochs = num_epochs
        self.log_every = log_every
        self.checkpoint_every = checkpoint_every
        self.validate_every = validate_every
        self.early_stop_patience = early_stop_patience
        self.grad_accum = gradient_accumulation_steps

        # Logging
        self.train_history = []
        self.val_history = []
        self.patience_counter = 0

    def train(self):
        """Main training loop."""
        print(f"Starting training for {self.num_epochs} epochs")
        print(f"Trainable parameters: {self.distiller.student.trainable_parameters():,}")

        for epoch in range(self.num_epochs):
            self.distiller.current_epoch = epoch
            epoch_loss = self.train_epoch(epoch)

            self.train_history.append(epoch_loss)

            # Validation
            if self.val_loader and epoch % self.validate_every == 0:
                val_loss = self.validate(epoch)
                self.val_history.append(val_loss)

                # Early stopping check
                if val_loss < self.distiller.best_loss:
                    self.distiller.best_loss = val_loss
                    self.patience_counter = 0
                    self.distiller.checkpoint(path="best.pt")
                else:
                    self.patience_counter += 1
                    if self.patience_counter >= self.early_stop_patience:
                        print(f"Early stopping at epoch {epoch}")
                        break

        print("Training complete.")
        return self.train_history, self.val_history

    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.distiller.student.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")

        for batch_idx, batch in enumerate(pbar):
            step_output = self.distiller.train_step(
                batch,
                generate_labels=True,
            )

            loss = step_output["loss"]
            total_loss += loss
            num_batches += 1
            self.distiller.global_step += 1

            # Logging
            if self.distiller.global_step % self.log_every == 0:
                avg_loss = total_loss / num_batches
                pbar.set_postfix({"loss": f"{avg_loss:.4f}"})

            # Checkpointing
            if self.distiller.global_step % self.checkpoint_every == 0:
                self.distiller.checkpoint()

        return total_loss / num_batches

    def validate(self, epoch: int) -> float:
        """Run validation."""
        self.distiller.student.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc=f"Val epoch {epoch}"):
                images = batch["image"].to(self.distiller.device)
                motions = batch["motion"]

                # Generate teacher labels
                target_frames = self.distiller.generate_teacher_outputs(
                    images, motions
                )

                # Student forward
                output = self.distiller.student(images, motions, target_frames=target_frames)
                pred_frames = output["pred_frames"]

                loss = self.distiller.loss_fn(pred_frames, target_frames)
                total_loss += loss.item()
                num_batches += 1

        avg_val_loss = total_loss / num_batches
        print(f"Epoch {epoch} val loss: {avg_val_loss:.4f}")
        return avg_val_loss