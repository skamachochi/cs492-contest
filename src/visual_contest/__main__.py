"""Convenience CLI entry point: `python -m visual_contest ...`."""

from pathlib import Path
import argparse

from . import augmentation, batch_generate, captions, generation
from .paths import (
    DEFAULT_LORA_DIR,
    DEFAULT_SDXL_MODEL,
    SAMPLES_DIR,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Utilities for the Nubjuki LoRA project.")
    sub = parser.add_subparsers(dest="command", required=True)

    cap = sub.add_parser("captions", help="Create caption files beside training images.")
    cap.add_argument("--image-dir", type=Path, default=Path("data/nubjuki/frames"))
    cap.add_argument(
        "--caption",
        default="nubjuki_mascot, wearing white shirt, standing pose, indoor lighting",
    )
    cap.set_defaults(
        func=lambda args: captions.create_caption_files(args.image_dir, args.caption)
    )

    aug = sub.add_parser("augment", help="Remove backgrounds and create solid variants.")
    aug.add_argument("--input-dir", type=Path, default=Path("data/nubjuki_train/10_nubjuki"))
    aug.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/nubjuki_train_augmented/10_nubjuki"),
    )
    aug.set_defaults(func=lambda args: augmentation.augment_directory(args.input_dir, args.output_dir))

    gen = sub.add_parser("generate", help="Run SDXL generation using the trained LoRA.")
    gen.add_argument("--prompt", default=generation.DEFAULT_PROMPT)
    gen.add_argument("--negative-prompt", default=generation.DEFAULT_NEGATIVE_PROMPT)
    gen.add_argument("--model-path", type=Path, default=DEFAULT_SDXL_MODEL)
    gen.add_argument("--lora-dir", type=Path, default=DEFAULT_LORA_DIR)
    gen.add_argument("--weight-name", default=None)
    gen.add_argument("--output", type=Path, default=SAMPLES_DIR / "generated_nubjuki.png")
    gen.add_argument("--steps", type=int, default=50)
    gen.add_argument("--guidance", type=float, default=7.5)
    gen.add_argument("--width", type=int, default=1024)
    gen.add_argument("--height", type=int, default=1024)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--device", default="cuda")
    gen.set_defaults(
        func=lambda args: print(
            f"Image written to {generation.generate_image(prompt=args.prompt, negative_prompt=args.negative_prompt, model_path=args.model_path, lora_dir=args.lora_dir, weight_name=args.weight_name, output_path=args.output, num_inference_steps=args.steps, guidance_scale=args.guidance, width=args.width, height=args.height, seed=args.seed, device=args.device)}"
        ),
    )

    batch = sub.add_parser(
        "batch",
        help="Generate a sequence of keyframes from a JSON/JSONL file.",
    )
    batch.add_argument("--keyframes", type=Path, required=True, help="Path to keyframe spec file.")
    batch.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write keyframe_XX.png files.",
    )
    batch.add_argument("--model-path", type=Path, default=DEFAULT_SDXL_MODEL)
    batch.add_argument("--lora-dir", type=Path, default=DEFAULT_LORA_DIR)
    batch.add_argument("--weight-name", default=None)
    batch.add_argument("--steps", type=int, default=50)
    batch.add_argument("--guidance", type=float, default=7.5)
    batch.add_argument("--width", type=int, default=1024)
    batch.add_argument("--height", type=int, default=1024)
    batch.add_argument("--device", default="cuda")
    batch.set_defaults(
        func=lambda args: batch_generate.generate_keyframes(
            keyframes_file=args.keyframes,
            output_dir=args.output_dir,
            model_path=args.model_path,
            lora_dir=args.lora_dir,
            weight_name=args.weight_name,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            width=args.width,
            height=args.height,
            device=args.device,
        )
    )

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
