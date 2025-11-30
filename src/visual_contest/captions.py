"""Utility for creating base caption files alongside training images."""

from pathlib import Path


def create_caption_files(image_dir: Path, base_caption: str) -> int:
    """Write a .txt next to each .png image if missing; returns count created."""
    image_dir = image_dir.expanduser()
    image_files = sorted(image_dir.glob("*.png"))
    if not image_files:
        print(f"No PNG files found in {image_dir}")
        return 0

    created = 0
    for image_path in image_files:
        txt_path = image_path.with_suffix(".txt")
        if txt_path.exists():
            print(f"Skipping {txt_path.name} (already exists)")
            continue

        txt_path.write_text(base_caption)
        created += 1
        print(f"Created {txt_path.name}")

    print(f"\nWrote {created} new caption files in {image_dir}")
    return created


def cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Create caption sidecar files for a directory of training images."
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path("data/nubjuki/frames"),
        help="Directory containing PNG training images.",
    )
    parser.add_argument(
        "--caption",
        default="nubjuki_mascot, standing on wooden floor, wooden background, wearing white shirt, standing pose, indoor lighting",
        help="Base caption text to write to each file.",
    )

    args = parser.parse_args()
    create_caption_files(args.image_dir, args.caption)


if __name__ == "__main__":
    cli()
