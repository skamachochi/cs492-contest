"""Batch generation from a keyframe specification file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, TypedDict

from .generation import (
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_PROMPT,
    create_pipeline,
    generate_image,
)
from .paths import DEFAULT_LORA_DIR, DEFAULT_SDXL_MODEL


class KeyframeSpec(TypedDict):
    keyframe: int
    prompt: str
    negative_prompt: str
    seed: int


def _normalize_entry(entry: dict) -> KeyframeSpec:
    key = (
        entry.get("keyframe")
        or entry.get("keyframe_number")
        or entry.get("frame")
        or entry.get("id")
    )
    if key is None:
        raise ValueError(f"Missing keyframe number in entry: {entry}")

    prompt = entry.get("prompt") or entry.get("text")
    if not prompt:
        raise ValueError(f"Missing prompt in entry: {entry}")

    negative = entry.get("negative_prompt") or entry.get("negative") or DEFAULT_NEGATIVE_PROMPT
    seed = int(entry.get("seed", 0))

    return KeyframeSpec(
        keyframe=int(key),
        prompt=str(prompt),
        negative_prompt=str(negative),
        seed=seed,
    )


def _load_from_json(path: Path) -> List[KeyframeSpec]:
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        # Allow {"keyframes": [...]} or {"frames": [...]}
        if "keyframes" in data and isinstance(data["keyframes"], list):
            data = data["keyframes"]
        elif "frames" in data and isinstance(data["frames"], list):
            data = data["frames"]
        else:
            raise ValueError("JSON object must contain a 'keyframes' or 'frames' list.")
    if not isinstance(data, list):
        raise ValueError("Expected a JSON array of keyframe objects.")
    return [_normalize_entry(item) for item in data]


def _load_from_json_lines(path: Path) -> List[KeyframeSpec]:
    entries: List[KeyframeSpec] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        entries.append(_normalize_entry(obj))
    return entries


def load_keyframes(path: Path) -> List[KeyframeSpec]:
    """Load keyframe specs from JSON or JSON Lines."""
    path = path.expanduser()
    suffix = path.suffix.lower()
    if suffix == ".json":
        specs = _load_from_json(path)
    elif suffix in {".jsonl", ".ndjson"}:
        specs = _load_from_json_lines(path)
    else:
        raise SystemExit(f"Unsupported keyframe file type: {path.suffix}. Use .json or .jsonl")

    specs.sort(key=lambda item: item["keyframe"])
    return specs


def generate_keyframes(
    keyframes_file: Path,
    output_dir: Path,
    model_path: Path | str = DEFAULT_SDXL_MODEL,
    lora_dir: Path | str = DEFAULT_LORA_DIR,
    weight_name: str | None = None,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.5,
    width: int = 1024,
    height: int = 1024,
    device: str = "cuda",
) -> List[Path]:
    """Generate images for each keyframe spec."""
    specs = load_keyframes(keyframes_file)
    output_dir = output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    pipe = create_pipeline(
        model_path=model_path,
        lora_dir=lora_dir,
        weight_name=weight_name,
        device=device,
    )

    results: List[Path] = []
    for spec in specs:
        outfile = output_dir / f"keyframe_{spec['keyframe']:02d}.png"
        path = generate_image(
            prompt=spec["prompt"] or DEFAULT_PROMPT,
            negative_prompt=spec["negative_prompt"],
            output_path=outfile,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            seed=spec["seed"],
            device=device,
            pipeline=pipe,
        )
        results.append(path)
        print(f"✓ keyframe {spec['keyframe']:02d} -> {path}")

    return results


def cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate a sequence of keyframes from a JSON/JSONL file."
    )
    parser.add_argument(
        "--keyframes",
        required=True,
        type=Path,
        help="Path to JSON or JSONL file with keyframe specs.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory to write generated keyframe_XX.png files.",
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_SDXL_MODEL)
    parser.add_argument("--lora-dir", type=Path, default=DEFAULT_LORA_DIR)
    parser.add_argument("--weight-name", default=None)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--device", default="cuda")

    args = parser.parse_args()
    generate_keyframes(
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


if __name__ == "__main__":
    cli()
