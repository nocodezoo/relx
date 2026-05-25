#!/bin/bash
# Step 2: Generate teacher/label pairs using LTX0.9.5
# Usage: bash scripts/02_generate_pairs.sh [--images ./data/property_images] [--output ./data/pairs]

set -e

IMAGE_DIR=${1:-./data/property_images}
OUTPUT_DIR=${2:-./data/pairs}

echo "=== RELX Step 2: Generating teacher/label pairs ==="
echo "Image directory: $IMAGE_DIR"
echo "Output directory: $OUTPUT_DIR"

mkdir -p "$OUTPUT_DIR"

# Generate motion annotations
python -m src.data.annotator \
    --output "$OUTPUT_DIR/motion_annotations.json" \
    --count $(ls "$IMAGE_DIR" | wc -l) \
    --mode random

echo "=== Step 2 complete ==="
echo "Motion annotations saved to $OUTPUT_DIR/motion_annotations.json"
echo "Run scripts/03_train.sh next to train the RELX student model"