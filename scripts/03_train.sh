#!/bin/bash
# Step 3: Train RELX student model via knowledge distillation
# Usage: bash scripts/03_train.sh [--config ./configs/relx-train.yaml]

set -e

CONFIG=${1:-./configs/relx-train.yaml}
IMAGE_DIR=${2:-./data/property_images}
PAIRS_DIR=${3:-./data/pairs}

echo "=== RELX Step 3: Training RELX student model ==="
echo "Config: $CONFIG"
echo "Image directory: $IMAGE_DIR"
echo "Pairs directory: $PAIRS_DIR"

python -m src.training.train \
    --config "$CONFIG" \
    --images "$IMAGE_DIR" \
    --pairs "$PAIRS_DIR" \
    --output ./models/relx-v1

echo "=== Step 3 complete ==="
echo "Trained model saved to ./models/relx-v1"
echo "Run scripts/04_export.sh next to export to ONNX/TensorRT"