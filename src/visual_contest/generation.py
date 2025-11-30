"""Image generation using the trained Nubjuki LoRA."""

from pathlib import Path
from typing import Optional

import torch
from diffusers import DiffusionPipeline

from .paths import (
    DEFAULT_LORA_DIR,
    DEFAULT_LORA_WEIGHTS,
    DEFAULT_SDXL_MODEL,
    SAMPLES_DIR,
    ensure_artifact_dirs,
)

DEFAULT_PROMPT = (
    "a concert stage at night, cinematic lighting, smoke and sparks, "
    "nubjuki mascot, small blue plush mascot wearing a white KAIST sweater, "
    "center stage, holding a microphone, stylized white goose with orange beak, "
    "playing an electric guitar, standing to the left"
)
DEFAULT_NEGATIVE_PROMPT = "low quality, blurry, distorted, deformed, blurry background, blank background"


def create_pipeline(
    model_path: Path | str = DEFAULT_SDXL_MODEL,
    lora_dir: Path | str = DEFAULT_LORA_DIR,
    weight_name: Optional[str] = None,
    device: str = "cuda",
) -> DiffusionPipeline:
    """Load the SDXL pipeline with LoRA weights once so it can be reused."""
    model_path = Path(model_path)
    lora_dir = Path(lora_dir)

    pipe = DiffusionPipeline.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    )
    pipe = pipe.to(device)

    weight_name = weight_name or DEFAULT_LORA_WEIGHTS.name
    pipe.load_lora_weights(str(lora_dir), weight_name=weight_name)
    return pipe


def generate_image(
    prompt: str = DEFAULT_PROMPT,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    model_path: Path | str = DEFAULT_SDXL_MODEL,
    lora_dir: Path | str = DEFAULT_LORA_DIR,
    weight_name: Optional[str] = None,
    output_path: Path | str = SAMPLES_DIR / "generated_nubjuki.png",
    num_inference_steps: int = 50,
    guidance_scale: float = 7.5,
    width: int = 1024,
    height: int = 1024,
    seed: int = 42,
    device: str = "cuda",
    pipeline: DiffusionPipeline | None = None,
) -> Path:
    """Generate an image using a LoRA fine-tuned SDXL model."""
    ensure_artifact_dirs()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pipe = pipeline or create_pipeline(
        model_path=model_path,
        lora_dir=lora_dir,
        weight_name=weight_name,
        device=device,
    )

    generator = torch.Generator(device=device).manual_seed(seed)
    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        width=width,
        height=height,
        generator=generator,
    ).images[0]

    image.save(output_path)
    return output_path


def cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate images using the Nubjuki LoRA.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Positive text prompt.")
    parser.add_argument(
        "--negative-prompt",
        default=DEFAULT_NEGATIVE_PROMPT,
        help="Negative text prompt.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_SDXL_MODEL,
        help="Base SDXL model path.",
    )
    parser.add_argument(
        "--lora-dir",
        type=Path,
        default=DEFAULT_LORA_DIR,
        help="Directory containing LoRA weights.",
    )
    parser.add_argument(
        "--weight-name",
        default=None,
        help="Specific weight file name (defaults to the training output).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=SAMPLES_DIR / "generated_nubjuki.png",
        help="Destination for the generated image.",
    )
    parser.add_argument("--steps", type=int, default=50, help="Number of inference steps.")
    parser.add_argument("--guidance", type=float, default=7.5, help="Classifier-free guidance scale.")
    parser.add_argument("--width", type=int, default=1024, help="Output width.")
    parser.add_argument("--height", type=int, default=1024, help="Output height.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", default="cuda", help="Torch device to use.")

    args = parser.parse_args()
    output_path = generate_image(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        model_path=args.model_path,
        lora_dir=args.lora_dir,
        weight_name=args.weight_name,
        output_path=args.output,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        width=args.width,
        height=args.height,
        seed=args.seed,
        device=args.device,
    )
    print(f"Image written to {output_path}")


if __name__ == "__main__":
    cli()
