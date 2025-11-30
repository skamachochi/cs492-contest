#!/bin/bash
# Training script for Nubjuki LoRA

set -e  # Exit on error

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

CONFIG_FILE="${REPO_ROOT}/config/train_nubjuki_lora.toml"

echo "Starting SDXL LoRA training for Nubjuki mascot..."
echo "================================================"
echo ""

# Run training using sd-scripts
uv run python sd-scripts/sdxl_train_network.py \
    --config_file="${CONFIG_FILE}"

echo ""
echo "================================================"
echo "Training completed!"
echo "Model saved to: artifacts/output/nubjuki_lora/"
echo "Logs saved to: artifacts/logs/"
