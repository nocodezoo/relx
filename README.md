# RELX

**Distilled Ken Burns video model for real estate property imagery.**
1/50th the size of LTX0.9.5, trained specifically for property Ken Burns camera motion.

## Quick Start

```bash
# Install
pip install relx

# Generate a Ken Burns video from a property image
python -m relx.generate --image property.jpg --direction zoom_in --zoom_ratio 1.5 --duration 5.0
```

## What is RELX?

RELX is a distilled, task-specific video generation model. Where LTX0.9.5 is a general-purpose video diffusion model (~5B params, 16GB VRAM), RELX is purpose-built for a single task: applying Ken Burns camera motion to property listing images.

**Architecture:**
- Frozen CLIP-ViT-L visual encoder (no training cost)
- Trainable temporal motion engine (~80M params)
- Quantized int8 VAE (frozen)

**Target:** ~100M total params, <4GB VRAM, <30s latency per 5s clip.

## Installation

```bash
pip install -e .
```

## Training

```bash
# Step 1: Scrape property images
bash scripts/01_scrape_images.sh

# Step 2: Generate teacher/label pairs
bash scripts/02_generate_pairs.sh

# Step 3: Train RELX student
bash scripts/03_train.sh

# Step 4: Export to ONNX/TensorRT
bash scripts/04_export.sh

# Step 5: Deploy to VPS
bash scripts/05_deploy.sh
```

## Project Structure

```
relx/
├── SPEC.md              # Architecture specification
├── README.md            # This file
├── pyproject.toml       # Python package config
├── src/
│   ├── relx/            # Core model architecture
│   │   ├── architecture.py   # RELXModel
│   │   ├── encoder.py        # FrozenCLIPEncoder
│   │   ├── temporal.py       # TemporalMotionEngine
│   │   ├── vae.py           # QuantizedVAE
│   │   ├── motion.py        # KenBurnsMotion definitions
│   │   └── inference.py     # RELXInferencer
│   ├── training/        # Knowledge distillation
│   │   ├── distiller.py     # Teacher-student orchestrator
│   │   ├── trainer.py       # Training loop
│   │   ├── losses.py        # LPIPS + MSE + Temporal
│   │   ├── student.py       # RELXStudent
│   │   └── teacher.py       # LTX0.9.5 teacher
│   ├── data/            # Data pipeline
│   │   ├── scraper.py       # Property image scraper
│   │   ├── annotator.py     # Ken Burns annotation
│   │   └── dataloader.py    # Training dataloaders
│   └── evaluation/      # Metrics and benchmarking
│       ├── metrics.py        # LPIPS, PSNR, SSIM
│       └── benchmark.py      # Latency/throughput benchmarks
├── configs/             # Training configs
├── scripts/             # Pipeline scripts
├── notebooks/           # Jupyter notebooks
├── tests/               # Unit tests
└── models/              # Model checkpoints
```

## Supported Motion Types

| Direction | Description |
|-----------|-------------|
| `zoom_in` | Slowly push into subject |
| `zoom_out` | Pull back from subject |
| `pan_left` | Slide camera left |
| `pan_right` | Slide camera right |
| `tilt_up` | Tilt camera upward |
| `tilt_down` | Tilt camera downward |
| `dolly_forward` | Move camera forward |
| `dolly_back` | Move camera backward |

**Speed curves:** `linear`, `ease_in`, `ease_out`, `ease_in_out`

## Performance Targets

| Metric | LTX0.9.5 | RELX Target |
|--------|----------|-------------|
| Parameters | ~5B | ~100M |
| VRAM | ~16GB | <4GB |
| Model size | ~20GB | ~100MB |
| Latency (5s clip) | ~90s | <30s |

## License

MIT