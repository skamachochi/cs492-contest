"""Common project paths used across scripts and CLIs."""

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

# Default model cache location (matches training config)
DEFAULT_SDXL_MODEL = (
    Path("/home/al/.cache/huggingface/hub")
    / "models--stabilityai--stable-diffusion-xl-base-1.0"
    / "snapshots"
    / "462165984030d82259a11f4367a4eed129e94a7b"
)


def ensure_artifact_dirs() -> None:
    """Create artifact directories if they do not exist."""
    for path in (ARTIFACTS_DIR, OUTPUT_DIR, LOGS_DIR, SAMPLES_DIR):
        path.mkdir(parents=True, exist_ok=True)
