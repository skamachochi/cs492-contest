"""Common project paths used across scripts and CLIs."""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
OUTPUT_DIR = ARTIFACTS_DIR / "output"
LOGS_DIR = ARTIFACTS_DIR / "logs"
SAMPLES_DIR = ARTIFACTS_DIR / "samples"

# Default training artifacts
DEFAULT_LORA_DIR = OUTPUT_DIR / "nubjuki_lora"
DEFAULT_LORA_WEIGHTS = DEFAULT_LORA_DIR / "nubjuki_lora.safetensors"

# Default model path or repo; can be overridden with SDXL_MODEL_PATH env.
DEFAULT_SDXL_MODEL = os.getenv("SDXL_MODEL_PATH", "stabilityai/stable-diffusion-xl-base-1.0")


def ensure_artifact_dirs() -> None:
    """Create artifact directories if they do not exist."""
    for path in (ARTIFACTS_DIR, OUTPUT_DIR, LOGS_DIR, SAMPLES_DIR):
        path.mkdir(parents=True, exist_ok=True)
