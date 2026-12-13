"""Audit the Dhad splits and export normalized NumPy images and labels."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageChops


SPLITS = ("train", "val", "test")
SPLIT_PRIORITY = {split: rank for rank, split in enumerate(SPLITS)}
LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهويء"
IMAGE_SHAPE = (32, 32, 1)


def build_class_map(dataset_root):
    folders = [path.name for path in (dataset_root / "train").iterdir() if path.is_dir()]
    folders.sort(key=lambda name: int(name.split("-", 1)[0]))
    prefixes = [int(name.split("-", 1)[0]) for name in folders]
    if prefixes != list(range(1, len(LETTERS) + 1)):
        raise ValueError("Expected one Dhad class folder for each numeric prefix from 1 to 29.")

    for split in SPLITS:
        split_folders = {path.name for path in (dataset_root / split).iterdir() if path.is_dir()}
        if split_folders != set(folders):
            raise ValueError(f"Class folders in {split} differ from the training folders.")

    return {"classes": [{"id": index, "folder": folder, "letter": LETTERS[index]}
                        for index, folder in enumerate(folders)]}


def grayscale_pixels(image, path):
    if image.size != (32, 32) or image.mode != "RGB":
        raise ValueError(f"Expected a 32 × 32 RGB PNG at {path}.")
    return np.asarray(image.convert("L"))


def build_manifest(dataset_root, class_map):
    groups = defaultdict(list)
    raw_counts = dict.fromkeys(SPLITS, 0)
    identical_channels = 0
    for split in SPLITS:
        for label in class_map["classes"]:
            folder = dataset_root / split / label["folder"]
            for path in sorted(folder.glob("*.png")):
                with Image.open(path) as image:
                    gray = grayscale_pixels(image, path)
                    red, green, blue = image.split()
                    if (ImageChops.difference(red, green).getbbox() is None
                            and ImageChops.difference(red, blue).getbbox() is None):
                        identical_channels += 1
                digest = hashlib.sha256(gray.tobytes()).hexdigest()
                groups[digest].append((split, path.relative_to(dataset_root).as_posix(), label["id"]))
                raw_counts[split] += 1

    retained = {split: [] for split in SPLITS}
    excluded = []
    duplicate_groups = []
    for digest, members in groups.items():
        if len({class_id for _, _, class_id in members}) != 1:
            paths = ", ".join(path for _, path, _ in members)
            raise ValueError(f"Identical grayscale images have different class labels: {paths}")
        # Keep held-out copies before validation or training copies of the same image.
        keep_split = max((split for split, _, _ in members), key=SPLIT_PRIORITY.__getitem__)
        if len(members) > 1:
            duplicate_groups.append({"sha256": digest, "retained_split": keep_split,
                                     "paths": [path for _, path, _ in members]})
        for split, path, class_id in members:
            if split == keep_split:
                retained[split].append({"path": path, "class_id": class_id})
            else:
                excluded.append({"path": path, "class_id": class_id,
                                 "reason": "exact_grayscale_duplicate_across_splits",
                                 "retained_split": keep_split, "sha256": digest})

    for split, rows in retained.items():
        rows.sort(key=lambda row: (row["class_id"], row["path"]))
        if {row["class_id"] for row in rows} != set(range(len(LETTERS))):
            raise ValueError(f"The retained {split} split is missing at least one class.")
    excluded.sort(key=lambda row: row["path"])

    manifest = {"dataset_root": dataset_root.as_posix(), "splits": retained, "excluded": excluded}
    audit = {"raw_counts": raw_counts, "images_with_identical_rgb_channels": identical_channels,
             "exact_duplicate_groups": duplicate_groups}
    return manifest, audit


def write_split(dataset_root, directory, split, rows):
    images = np.lib.format.open_memmap(directory / f"{split}_images.npy", mode="w+",
                                      dtype=np.float32, shape=(len(rows), *IMAGE_SHAPE))
    labels = np.empty(len(rows), dtype=np.int64)
    for index, row in enumerate(rows):
        path = dataset_root / row["path"]
        with Image.open(path) as image:
            gray = grayscale_pixels(image, path)
        # Put the grayscale channel last and scale integer pixel values to [0, 1].
        images[index] = gray[..., np.newaxis].astype(np.float32) / np.float32(255.0)
        labels[index] = row["class_id"]

    pixel_range = [float(images.min()), float(images.max())]
    images.flush()
    np.save(directory / f"{split}_labels.npy", labels, allow_pickle=False)
    return {"images": f"{split}_images.npy", "labels": f"{split}_labels.npy",
            "image_shape": list(images.shape), "image_dtype": str(images.dtype),
            "pixel_range": pixel_range, "label_dtype": str(labels.dtype)}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset/Dhad/Dhad_Dataset"),
                        help="Dhad folder containing train, val, and test")
    parser.add_argument("--output", required=True, type=Path, help="New directory for the export")
    args = parser.parse_args()

    if args.output.exists() or args.output.is_symlink():
        parser.error(f"Choose a new output directory. {args.output} already exists.")

    class_map = build_class_map(args.dataset_root)
    manifest, audit = build_manifest(args.dataset_root, class_map)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dhad-export-", dir=args.output.parent) as temp_dir:
        stage = Path(temp_dir) / "export"
        stage.mkdir()
        prepared = {}
        for split, rows in manifest["splits"].items():
            prepared[split] = write_split(args.dataset_root, stage, split, rows)
            print(f"{split}: {len(rows):,} images with shape {prepared[split]['image_shape']}", flush=True)

        report = {
            **audit,
            "retained_counts": {split: len(rows) for split, rows in manifest["splits"].items()},
            "excluded_count": len(manifest["excluded"]),
            "split_priority_highest_first": list(reversed(SPLITS)),
            "preprocessing": {"color_mode": "L", "image_shape": list(IMAGE_SHAPE),
                              "divide_by": 255.0, "resize": False, "augmentation": False},
            "prepared_arrays": prepared,
        }
        write_json(stage / "dhad_class_map.json", class_map)
        write_json(stage / "dhad_manifest.json", manifest)
        write_json(stage / "dhad_preprocessing_report.json", report)
        stage.rename(args.output)

    print(f"Wrote the preprocessing outputs to {args.output}.")


if __name__ == "__main__":
    main()
