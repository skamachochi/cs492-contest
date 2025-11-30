"""Background removal and recoloring utilities for LoRA training data."""

from pathlib import Path
from typing import Dict

from PIL import Image

from .paths import ensure_artifact_dirs

DEFAULT_BACKGROUNDS: Dict[str, tuple[int, int, int]] = {
    "white": (255, 255, 255),
    "gray": (180, 180, 180),
    "light": (220, 220, 220),
    "dark": (60, 60, 60),
}


def ensure_rembg_available() -> None:
    """Exit early with a helpful message if rembg is missing."""
    try:
        import rembg  # noqa: F401
    except ImportError:
        raise SystemExit(
            "rembg is not installed. Run `uv sync` (or `uv pip install rembg`) and rerun."
        )


def _clean_caption(text: str) -> str:
    replacements = ("indoor lighting", "studio lighting")
    for phrase in replacements:
        text = text.replace(f"{phrase}, ", "")
        text = text.replace(f", {phrase}", "")
        text = text.replace(phrase, "")
    return text.strip(" ,")


def _remove_background(image: Image.Image) -> Image.Image:
    from rembg import remove

    return remove(image)


def augment_image(
    image_path: Path,
    output_dir: Path,
    backgrounds: Dict[str, tuple[int, int, int]] | None = None,
) -> list[Path]:
    """Remove the background, apply solid colors, and write updated captions."""
    ensure_artifact_dirs()
    backgrounds = backgrounds or DEFAULT_BACKGROUNDS
    output_dir.mkdir(parents=True, exist_ok=True)

    base_image = Image.open(image_path).convert("RGB")
    cutout = _remove_background(base_image)

    caption_path = image_path.with_suffix(".txt")
    caption = caption_path.read_text().strip() if caption_path.exists() else None
    if caption:
        caption = _clean_caption(caption)

    created_files: list[Path] = []
    for name, rgb in backgrounds.items():
        bg = Image.new("RGB", cutout.size, rgb)
        if cutout.mode == "RGBA":
            bg.paste(cutout, mask=cutout.split()[3])
        else:
            bg.paste(cutout)

        new_path = output_dir / f"{image_path.stem}_{name}.png"
        bg.save(new_path)
        created_files.append(new_path)

        if caption:
            (output_dir / f"{image_path.stem}_{name}.txt").write_text(caption)

    return created_files


def augment_directory(
    input_dir: Path,
    output_dir: Path,
    backgrounds: Dict[str, tuple[int, int, int]] | None = None,
) -> int:
    """Process every image in a directory and return the count processed."""
    ensure_rembg_available()
    backgrounds = backgrounds or DEFAULT_BACKGROUNDS

    input_dir = input_dir.expanduser()
    output_dir = output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(list(input_dir.glob("*.png")) + list(input_dir.glob("*.jpg")))
    if not image_files:
        raise SystemExit(f"No .png or .jpg images found in {input_dir}")

    total = 0
    for img_path in image_files:
        created = augment_image(img_path, output_dir, backgrounds)
        total += 1
        print(f"{img_path.name}: created {len(created)} variants")

    print(f"\nProcessed {total} images into {output_dir}")
    print(f"Background variants per image: {len(backgrounds)}")
    return total


def cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Remove backgrounds and create solid-color variants for LoRA training."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/nubjuki_train/10_nubjuki"),
        help="Directory of source PNG/JPG files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/nubjuki_train_augmented/10_nubjuki"),
        help="Destination for augmented images and captions.",
    )

    args = parser.parse_args()
    augment_directory(args.input_dir, args.output_dir)


if __name__ == "__main__":
    cli()
