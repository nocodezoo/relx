"""RELX inference pipeline — end-to-end Ken Burns video generation."""

import torch
from typing import Optional, Union
from PIL import Image
import numpy as np

from .architecture import RELXModel, RELXOutput
from .motion import KenBurnsMotion


class RELXInferencer:
    """
    High-level inference interface for RELX.
    Wraps the RELXModel with image preprocessing and output handling.
    """

    def __init__(
        self,
        model: RELXModel,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.model = model.to(device)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def generate(
        self,
        image: Union[Image.Image, torch.Tensor],
        motion: KenBurnsMotion,
        output_fps: int = 24,
        return_latents: bool = False,
    ) -> RELXOutput:
        """
        Generate a Ken Burns video from a property image.

        Args:
            image: PIL Image or [3, H, W] torch tensor
            motion: KenBurnsMotion defining camera movement
            output_fps: frames per second for output timing
            return_latents: include latent frames in output

        Returns:
            RELXOutput containing decoded video frames
        """
        # Preprocess image to tensor
        if isinstance(image, Image.Image):
            image_tensor = self._preprocess_image(image)
        else:
            image_tensor = image

        # Move to device
        image_tensor = image_tensor.to(self.device)

        # Run RELX forward pass
        output = self.model(image_tensor, motion, return_latents=return_latents)

        return output

    def _preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Preprocess PIL Image to CLIP-compatible tensor."""
        # Import open_clip for transforms
        import open_clip

        # Get CLIP preprocess (matches what encoder uses)
        _, preprocess, _ = open_clip.create_model_and_transforms(
            self.model.clip_encoder.model_name,
            pretrained=self.model.clip_encoder.pretrained,
        )

        tensor = preprocess(image).unsqueeze(0)  # Add batch dim
        return tensor

    def generate_batch(
        self,
        images: list[Image.Image],
        motions: list[KenBurnsMotion],
    ) -> list[RELXOutput]:
        """
        Generate Ken Burns videos for a batch of images.

        Args:
            images: list of PIL Images
            motions: list of KenBurnsMotion (one per image)

        Returns:
            list of RELXOutput (one per image)
        """
        outputs = []
        for img, mot in zip(images, motions):
            outputs.append(self.generate(img, mot))
        return outputs

    def export_video(
        self,
        output: RELXOutput,
        output_path: str,
        codec: str = "libx264",
    ):
        """
        Save RELXOutput as a video file.

        Args:
            output: RELXOutput from generate()
            output_path: path to save .mp4 video
            codec: video codec (default libx264)
        """
        import cv2

        frames = output.video_frames  # [T, 3, H, W]
        T = frames.shape[1]

        # Convert tensors to numpy
        fourcc = cv2.VideoWriter_fourcc(*codec)
        h, w = frames.shape[3], frames.shape[4]
        writer = cv2.VideoWriter(output_path, fourcc, 24, (w, h))

        for t in range(T):
            frame = frames[0, t].permute(1, 2, 0).cpu().numpy()  # [H, W, 3]
            frame = (frame * 255).astype(np.uint8)
            writer.write(frame)

        writer.release()
        print(f"Video saved to {output_path}")

    def benchmark(
        self,
        image: Image.Image,
        motion: KenBurnsMotion,
        num_runs: int = 10,
    ) -> dict:
        """
        Benchmark inference latency.

        Returns:
            dict with mean, median, p95 latency in ms
        """
        import time

        latencies = []
        for _ in range(num_runs):
            start = time.perf_counter()
            self.generate(image, motion)
            latencies.append((time.perf_counter() - start) * 1000)

        latencies = sorted(latencies)
        return {
            "mean_ms": np.mean(latencies),
            "median_ms": np.median(latencies),
            "p95_ms": latencies[int(len(latencies) * 0.95)],
            "min_ms": min(latencies),
            "max_ms": max(latencies),
        }