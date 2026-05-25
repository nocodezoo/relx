#!/bin/bash
# Step 5: Deploy RELX to VPS
# Usage: bash scripts/05_deploy.sh [--model ./models/exported] [--vps user@host:path]

set -e

MODEL_DIR=${1:-./models/exported}
VPS_HOST=${2:-root@95.111.236.104}
VPS_PATH=${3:-/opt/relx}

echo "=== RELX Step 5: Deploying to VPS ==="
echo "Model directory: $MODEL_DIR"
echo "VPS host: $VPS_HOST"
echo "VPS path: $VPS_PATH"

# Copy model files to VPS
rsync -avz --progress "$MODEL_DIR/" "$VPS_HOST:$VPS_PATH/"

# Restart RELX service
ssh "$VPS_HOST" "systemctl restart relx"

echo "=== Step 5 complete ==="
echo "RELX deployed to $VPS_HOST:$VPS_PATH"
echo "Service restarted. Check status with: ssh $VPS_HOST 'systemctl status relx'"