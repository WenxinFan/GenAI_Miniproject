from pathlib import Path


IMAGE_DIR = Path("data/plush_dog/images")
CAPTION_DIR = Path("data/plush_dog/captions")
TOKEN = "sksdog"


def build_caption(stem: str) -> str:
    # Default safe caption. Edit per image after bootstrapping.
    return f"a photo of {TOKEN}, a cute orange-brown plush dog toy"


def main() -> None:
    CAPTION_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = []
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        image_paths.extend(sorted(IMAGE_DIR.glob(pattern)))

    if not image_paths:
        print(f"No images found in {IMAGE_DIR}")
        return

    for image_path in image_paths:
        caption_path = CAPTION_DIR / f"{image_path.stem}.txt"
        if caption_path.exists():
            continue
        caption_path.write_text(build_caption(image_path.stem) + "\n", encoding="utf-8")
        print(f"Created {caption_path}")


if __name__ == "__main__":
    main()
