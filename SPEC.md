# RELX — Real Estate Latent Transformer

**Distilled Ken Burns video model for property imagery.**
1/50th LTX0.9.5 parameter count, frozen visual encoder + trainable temporal motion engine.

---

## Problem Statement

LTX0.9.5 is a general video diffusion model carrying the full weight of human/animal/scene generation. The vybord.com video pipeline only needs **camera motion applied to frozen property images** — no generation, no text conditioning, no scene synthesis. That's a fundamentally different task.

**Target:** ~100M trainable params (~100MB), <4GB VRAM, <30s latency per 5s clip.
**Current:** LTX0.9.5 ~5B params, ~16GB VRAM.

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│                        RELX Inference Pipeline                        │
├──────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  [Property Image]                                                     │
│       │                                                               │
│       ▼                                                               │
│  ┌─────────────┐    ┌──────────────────────────────────────────┐    │
│  │ CLIP-ViT-L  │───▶│         Temporal Motion Engine            │    │
│  │ (frozen)    │    │  ┌────────────────────────────────────┐   │    │
│  └─────────────┘    │  │  3× Temporal Attention Blocks      │   │    │
│                     │  │  2× Feed-Forward Layers            │   │    │
│                     │  └────────────────────────────────────┘   │    │
│                     │              (trainable ~80M params)       │    │
│                     └──────────────────────────────────────────┘    │
│                                   │                                  │
│                                   ▼                                  │
│                        ┌─────────────────────┐                       │
│                        │  Quantized VAE      │                       │
│                        │  (int8, frozen)     │                       │
│                        └─────────────────────┘                       │
│                                   │                                  │
│                                   ▼                                  │
│                        [Ken Burns Video Clip]                        │
│                                                                       │
└──────────────────────────────────────────────────────────────────────┘
```

### Module A — Frozen Visual Encoder
- **Model:** CLIP-ViT-L/14 (407M params, zero training cost)
- **Role:** Encode property images into latent semantic representations
- **Status:** Frozen — no gradient updates during training
- **Rationale:** CLIP already understands walls/roofs/pools — we don't retrain spatial understanding

### Module B — Trainable Temporal Motion Engine
- **Architecture:** 3 temporal attention blocks + 2 feed-forward layers
- **Parameters:** ~80M trainable
- **Input:** Single image latent + motion vector (pan/tilt/zoom/dolly direction + speed)
- **Output:** T latent frames (8-frame clips at 24fps = ~333ms of video)
- **Design:** No cross-attention, no text conditioning — pure camera motion synthesis

### Module C — Quantized VAE
- **Role:** Encode input image to latent space, decode generated latent frames to output video
- **Status:** Frozen, quantized to int8
- **Memory reduction:** 4x smaller than fp16

---

## Motion Vector Format

```python
@dataclass
class KenBurnsMotion:
    direction: str        # "zoom_in" | "zoom_out" | "pan_left" | "pan_right" | "tilt_up" | "tilt_down" | "dolly_forward" | "dolly_back"
    zoom_ratio: float     # 1.0 to 1.8 (1.0 = no zoom, 1.8 = 1.8x zoom)
    duration_s: float     # 3.0 to 8.0 seconds
    speed_curve: str      # "linear" | "ease_in" | "ease_out" | "ease_in_out"
    fps: int              # 24
    total_frames: int      # duration_s * fps
```

---

## Training Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│ FOR EACH epoch:                                            │
│   ├─ Sample 512 property images (batch parallel)           │
│   ├─ Sample random Ken Burns params per image              │
│   ├─ Run LTX0.9.5 (teacher, frozen) → target clip         │
│   ├─ Run RELX (student) → predicted clip                   │
│   ├─ Compute temporal loss (LPIPS + MSE on frames)         │
│   └─ Backprop through temporal blocks only                │
│                                                             │
│ Prune when: validation LPIPS < 0.02 (converged)            │
└─────────────────────────────────────────────────────────────┘
```

**Synthetic training pairs generated via:**
1. Pull 10K property listing images from listing_factory (v3.vybord.com)
2. For each image, generate random Ken Burns parameters
3. Use LTX0.9.5 (eval mode) to render ground-truth Ken Burns clips
4. Pair: (image + motion_vector) → (target_video_frames)

**Expected training time:** 4-8 hours on a single A100 (80GB VRAM)

---

## Deployment Target

| Metric | LTX0.9.5 | RELX |
|--------|----------|------|
| Parameters | ~5B | ~100M |
| VRAM | ~16GB | <4GB |
| Model size | ~20GB | ~100MB |
| Latency (5s clip) | ~90s | <30s |
| Target use case | General video gen | Property Ken Burns only |

---

## Directory Structure

```
relx/
├── SPEC.md                    # This file
├── README.md                  # Quick start guide
├── pyproject.toml             # Python package config
├── .gitignore
├── .env.example               # Environment variables template
│
├── src/
│   ├── __init__.py
│   ├── relx/
│   │   ├── __init__.py
│   │   ├── architecture.py    # Core RELX model architecture
│   │   ├── motion.py          # Ken Burns motion vector definitions
│   │   ├── encoder.py         # Frozen CLIP visual encoder
│   │   ├── temporal.py        # Trainable temporal blocks
│   │   ├── vae.py             # Quantized VAE wrapper
│   │   └── inference.py       # RELX inference pipeline
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── dataset.py         # Synthetic training pair generator
│   │   ├── teacher.py         # LTX0.9.5 teacher inference
│   │   ├── student.py         # RELX student model
│   │   ├── losses.py          # LPIPS + MSE temporal losses
│   │   ├── trainer.py         # Training loop
│   │   └── distiller.py       # Knowledge distillation orchestrator
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── scraper.py         # Property image scraper (listing_factory)
│   │   ├── annotator.py       # Ken Burns parameter sampler
│   │   └── dataloader.py      # Training data loader
│   │
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py         # LPIPS, PSNR, SSIM evaluation
│       └── benchmark.py       # Benchmark suite
│
├── configs/
│   ├── relx-base.yaml         # Base model config
│   ├── relx-train.yaml       # Training config
│   └── relx-eval.yaml        # Evaluation config
│
├── scripts/
│   ├── 01_scrape_images.sh   # Step 1: scrape property images
│   ├── 02_generate_pairs.sh  # Step 2: generate teacher/label pairs
│   ├── 03_train.sh           # Step 3: train RELX student
│   ├── 04_export.sh          # Step 4: export to ONNX/TensorRT
│   └── 05_deploy.sh          # Step 5: deploy to VPS
│
├── notebooks/
│   ├── 01_visualize_dataset.ipynb   # Inspect scraped images
│   ├── 02_teacher_preview.ipynb    # Preview LTX teacher outputs
│   ├── 03_training_dashboard.ipynb  # Monitor training curves
│   └── 04_eval_results.ipynb       # Final evaluation metrics
│
├── tests/
│   ├── __init__.py
│   ├── test_architecture.py
│   ├── test_motion.py
│   ├── test_temporal.py
│   └── test_inference.py
│
└── models/
    ├── .gitkeep              # Download/checkpoint storage
    ├── relx-v1/              # Trained RELX weights
    └── vae-int8/            # Quantized VAE weights
```

---

## Dependencies

```
torch>=2.1.0
transformers>=4.35.0
diffusers>=0.25.0
open-clip-torch>=2.24.0
lpips>=0.1.4
torchmetrics>=1.2.0
wandb>=0.16.0
onnxruntime>=1.17.0
tensorrt>=10.0.0
```

---

## Status

- [ ] **T1:** Scrape 10K property images from listing_factory
- [ ] **T2:** Build RELX student architecture (PyTorch)
- [ ] **T3:** Generate motion annotation pipeline
- [ ] **T4:** Run teacher inference (LTX0.9.5) to generate synthetic pairs
- [ ] **T5:** Train/finetune temporal blocks on synthetic pairs
- [ ] **T6:** Export to ONNX/TensorRT for VPS deployment
- [ ] **T7:** Integrate with vybord.com video pipeline

---

*Last updated: 2026-05-24 | Ryelan persona active*