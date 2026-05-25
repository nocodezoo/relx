"""Quantized VAE wrapper — int8 encoding/decoding for property images and frames."""

import torch
import torch.nn as nn
from typing import Optional, Tuple
import onnx
import onnxruntime as ort


class QuantizedVAE(nn.Module):
    """
    Wrapper around a pretrained VAE for latent encoding/decoding.
    Quantized to int8 to reduce memory footprint by 4x.
    """

    def __init__(
        self,
        vae_model_name: str = "stabilityai/sd-vae-ft-mse",
        quantization: str = "int8",
    ):
        super().__init__()
        # Lazy import diffusers
        from diffusers import AutoencoderKL

        self.vae = AutoencoderKL.from_pretrained(
            vae_model_name,
            torch_dtype=torch.float16,
        )
        self.quantization = quantization

        if quantization == "int8":
            self._quantize()

    def _quantize(self):
        """Quantize VAE weights to int8."""
        # Dynamic quantization of linear layers
        self.vae = torch.quantization.quantize_dynamic(
            self.vae,
            {torch.nn.Linear},
            dtype=torch.qint8,
        )

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """
        Encode images to latent space.

        Args:
            images: [B, 3, H, W] RGB images (fp16)

        Returns:
            latents: [B, 4, H//8, W//8] latent tensors
        """
        with torch.no_grad():
            latents = self.vae.encode(images).latent_dist.sample()
            latents = latents * 0.18215  # scaling factor used in SD
        return latents

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """
        Decode latents back to images.

        Args:
            latents: [B, 4, H//8, W//8] latent tensors

        Returns:
            images: [B, 3, H, W] RGB images (fp16)
        """
        with torch.no_grad():
            latents = latents / 0.18215
            images = self.vae.decode(latents).sample
        return images

    def to(self, *args, **kwargs):
        """Override to keep VAE in eval mode."""
        self.vae.eval()
        return super().to(*args, **kwargs)


class ONNXVAEWrapper:
    """
    ONNX-exported VAE for inference via ONNXRuntime.
    Lower memory footprint than PyTorch runtime.
    """

    def __init__(self, onnx_path: str, providers: Optional[list] = None):
        if providers is None:
            providers = ["CPUExecutionProvider", "CUDAExecutionProvider"]

        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def encode(self, images: "np.ndarray") -> "np.ndarray":
        """Encode images to latents via ONNX."""
        return self.session.run([self.output_name], {self.input_name: images})[0]

    def decode(self, latents: "np.ndarray") -> "np.ndarray":
        """Decode latents to images via ONNX."""
        return self.session.run([self.output_name], {self.input_name: latents})[0]

    def export_from_torch(self, torch_vae: nn.Module, output_path: str, opset: int = 14):
        """
        Export a PyTorch VAE to ONNX format.

        Args:
            torch_vae: QuantizedVAE instance
            output_path: where to save the .onnx file
            opset: ONNX opset version
        """
        import numpy as np

        # Dummy inputs for tracing
        dummy_image = torch.randn(1, 3, 512, 512, dtype=torch.float16)

        torch.onnx.export(
            torch_vae.vae,
            dummy_image,
            output_path,
            input_names=["images"],
            output_names=["latents"],
            dynamic_axes={
                "images": {0: "batch", 2: "height", 3: "width"},
                "latents": {0: "batch", 2: "h", 3: "w"},
            },
            opset_version=opset,
        )
        print(f"VAE exported to {output_path}")