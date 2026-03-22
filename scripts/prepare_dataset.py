from pathlib import Path
import csv


IMAGE_DIR = Path("data/plush_dog/images")
CAPTION_DIR = Path("data/plush_dog/captions")
METADATA_PATH = Path("data/plush_dog/metadata.csv")


def main() -> None:
    image_paths = []
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        image_paths.extend(sorted(IMAGE_DIR.glob(pattern)))

    if not image_paths:
        raise SystemExit(f"No training images found in {IMAGE_DIR}")

    rows = []
    missing_captions = []

    for image_path in image_paths:
        caption_path = CAPTION_DIR / f"{image_path.stem}.txt"
        if not caption_path.exists():
            missing_captions.append(caption_path.name)
            continue

        caption = caption_path.read_text(encoding="utf-8").strip()
        rows.append(
            {
                "file_name": image_path.name,
                "text": caption,
            }
        )

    if missing_captions:
        print("Missing caption files:")
        for item in missing_captions:
            print(f"  - {item}")
        raise SystemExit("Please create the missing caption files first.")

    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with METADATA_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file_name", "text"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {METADATA_PATH}")


if __name__ == "__main__":
    main()
