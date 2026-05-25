#!/bin/bash
# Step 4: Export RELX to ONNX/TensorRT for VPS deployment
# Usage: bash scripts/04_export.sh [--model ./models/relx-v1] [--output ./models/exported]

set -e

MODEL_DIR=${1:-./models/relx-v1}
OUTPUT_DIR=${2:-./models/exported}

echo "=== RELX Step 4: Exporting to ONNX/TensorRT ==="
echo "Model directory: $MODEL_DIR"
echo "Output directory: $OUTPUT_DIR"

mkdir -p "$OUTPUT_DIR"

# Export temporal engine to ONNX
python -m src.evaluation.export \
    --model "$MODEL_DIR" \
    --output "$OUTPUT_DIR" \
    --format onnx

# Quantize and export to TensorRT
python -m src.evaluation.export \
    --model "$OUTPUT_DIR/relx.onnx" \
    --output "$OUTPUT_DIR" \
    --format tensorrt

echo "=== Step 4 complete ==="
echo "Exported models saved to $OUTPUT_DIR"
echo "Run scripts/05_deploy.sh next to deploy to VPS"