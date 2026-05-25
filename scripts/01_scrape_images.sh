#!/bin/bash
# Step 1: Scrape property images from listing_factory
# Usage: bash scripts/01_scrape_images.sh [--max 10000] [--output ./data/property_images]

set -e

MAX_IMAGES=${1:-10000}
OUTPUT_DIR=${2:-./data/property_images}

echo "=== RELX Step 1: Scraping property images ==="
echo "Max images: $MAX_IMAGES"
echo "Output directory: $OUTPUT_DIR"

python -m src.data.scraper \
    --output "$OUTPUT_DIR" \
    --max "$MAX_IMAGES"

echo "=== Step 1 complete ==="
echo "Scraped images saved to $OUTPUT_DIR"