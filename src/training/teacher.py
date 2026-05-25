"""LTX0.9.5 teacher inference — frozen teacher for knowledge distillation."""

import torch
from typing import Optional
from PIL import Image
import numpy as np


class TeacherModel:
    """
    Wrapper around LTX0.9.5 video diffusion model as teacher.
    Generates ground-truth Ken Burns clips for training data synthesis.
    """

    def __init__(
        self,
        model_path: str = "lightricks/LTX-Video",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        dtype: torch.dtype = torch.float16,
    ):
        self.device = device
        self.dtype = dtype

        # Lazy load diffusers + transformers
        self.pipeline = None
        self.model_path = model_path

    def _load(self):
        """Lazy load the model pipeline."""
        if self.pipeline is not None:
            return

        print("Loading LTX0.9.5 teacher model (this may take a few minutes)...")
        from diffusers import LTXPipeline

        self.pipeline = LTXPipeline.from_pretrained(
            self.model_path,
            torch_dtype=self.dtype,
        )
        self.pipeline = self.pipeline.to(self.device)
        self.pipeline.eval()
        print("Teacher model loaded.")

    @torch.no_grad()
    def generate(
        self,
        image: Image.Image,
        motion,
        num_frames: int = 8,
        height: int = 512,
        width: int = 512,
        num_inference_steps: int = 50,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """
        Generate a Ken Burns video using LTX0.9.5 as teacher.

        Args:
            image: PIL Image of property
            motion: KenBurnsMotion defining camera movement
            num_frames: number of frames to generate
            height/width: output resolution
            num_inference_steps: denoising steps
            guidance_scale: CFG scale (1.0 = no guidance for motion-only task)

        Returns:
            frames: [T, 3, H, W] tensor of RGB frames
        """
        self._load()

        # Build text prompt from motion parameters
        prompt = self._motion_to_prompt(motion)

        # Run LTX pipeline
        output = self.pipeline(
            prompt=prompt,
            image=image,
            num_frames=num_frames,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
        )

        frames = output.frames[0]  # List of PIL Images or tensors
        # Convert to torch tensor [T, 3, H, W]
        if isinstance(frames[0], Image.Image):
            frames = torch.stack([
                self._pil_to_tensor(img) for img in frames
            ])
        else:
            frames = torch.stack(frames)

        return frames

    def _motion_to_prompt(self, motion) -> str:
        """Convert KenBurnsMotion to a text prompt for LTX."""
        direction_descriptions = {
            "zoom_in": "slowly zooming in",
            "zoom_out": "slowly zooming out",
            "pan_left": "slowly panning left",
            "pan_right": "slowly panning right",
            "tilt_up": "slowly tilting up",
            "tilt_down": "slowly tilting down",
            "dolly_forward": "slowly dollying forward",
            "dolly_back": "slowly dollying back",
        }
        base = direction_descriptions.get(motion.direction, "slow camera movement")
        zoom = f"with {motion.zoom_ratio:.1f}x zoom" if motion.zoom_ratio > 1.0 else ""
        speed = f"with {motion.speed_curve.value} easing" if motion.speed_curve.value != "linear" else ""
        return f"Real estate interior, {base} {zoom} {speed}, cinematic camera motion, high quality".strip()

    def _pil_to_tensor(self, img: Image.Image) -> torch.Tensor:
        """Convert PIL Image to [3, H, W] torch tensor normalized to [0, 1]."""
        arr = np.array(img).astype(np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    def generate_batch(
        self,
        images: list[Image.Image],
        motions: list,
        **kwargs
    ) -> list[torch.Tensor]:
        """Generate teacher outputs for a batch of images."""
        return [self.generate(img, mot, **kwargs) for img, mot in zip(images, motions)]