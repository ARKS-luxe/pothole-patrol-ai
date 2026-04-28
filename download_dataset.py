"""
Pothole Patrol - Dataset Downloader
====================================
Downloads the Pothole Image Segmentation Dataset from Kaggle and organizes it
into the expected directory structure for training.

Prerequisites:
    1. Install kaggle: pip install kaggle
    2. Place your kaggle.json API token at: C:\\Users\\<username>\\.kaggle\\kaggle.json
       (Download from https://www.kaggle.com/settings -> API -> Create New Token)

Usage:
    python download_dataset.py
"""

import os
import sys
import zipfile
import shutil
from pathlib import Path


def download_dataset():
    """Download and extract the pothole segmentation dataset from Kaggle."""

    PROJECT_ROOT = Path(__file__).parent.resolve()
    DATA_DIR = PROJECT_ROOT / "data"
    DATASET_SLUG = "farzadnekouei/pothole-image-segmentation-dataset"
    ZIP_NAME = "pothole-image-segmentation-dataset.zip"

    # ------------------------------------------------------------------
    # Step 1: Check Kaggle credentials
    # ------------------------------------------------------------------
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print("=" * 60)
        print("ERROR: Kaggle API token not found!")
        print(f"  Expected location: {kaggle_json}")
        print()
        print("  To fix this:")
        print("  1. Go to https://www.kaggle.com/settings")
        print("  2. Scroll to 'API' section -> Click 'Create New Token'")
        print("  3. Save the downloaded kaggle.json to the path above")
        print("=" * 60)
        sys.exit(1)

    # ------------------------------------------------------------------
    # Step 2: Download the dataset
    # ------------------------------------------------------------------
    print("[1/3] Downloading dataset from Kaggle...")
    print(f"      Dataset: {DATASET_SLUG}")
    print(f"      Target:  {DATA_DIR}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Use kaggle CLI via os.system for simplicity
    cmd = f'kaggle datasets download -d {DATASET_SLUG} -p "{DATA_DIR}" --force'
    exit_code = os.system(cmd)
    if exit_code != 0:
        print("ERROR: Kaggle download failed. Check your API token and internet connection.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Step 3: Extract the ZIP
    # ------------------------------------------------------------------
    zip_path = DATA_DIR / ZIP_NAME
    if not zip_path.exists():
        # Try alternate naming
        zips = list(DATA_DIR.glob("*.zip"))
        if zips:
            zip_path = zips[0]
        else:
            print("ERROR: No ZIP file found after download.")
            sys.exit(1)

    print(f"\n[2/3] Extracting {zip_path.name}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)
    print(f"      Extracted to: {DATA_DIR}")

    # Clean up ZIP
    zip_path.unlink()

    # ------------------------------------------------------------------
    # Step 4: Organize into train/valid structure
    # ------------------------------------------------------------------
    print("\n[3/3] Organizing dataset structure...")

    # The dataset typically has train/valid folders with images/ and labels/ subfolders
    # Detect the structure
    expected_dirs = ["train", "valid"]
    for split in expected_dirs:
        split_dir = None
        # Search recursively for the split folder
        for candidate in DATA_DIR.rglob(split):
            if candidate.is_dir():
                split_dir = candidate
                break

        if split_dir is None:
            print(f"  WARNING: '{split}' split not found in dataset.")
            continue

        # If it's nested, move it up to data/train, data/valid
        target = DATA_DIR / split
        if split_dir != target:
            if target.exists():
                shutil.rmtree(target)
            shutil.move(str(split_dir), str(target))

        # Verify images and labels exist
        images_dir = target / "images"
        labels_dir = target / "labels"
        if images_dir.exists() and labels_dir.exists():
            n_images = len(list(images_dir.glob("*")))
            n_labels = len(list(labels_dir.glob("*")))
            print(f"  ✓ {split}: {n_images} images, {n_labels} labels")
        else:
            print(f"  ⚠ {split}: Unexpected folder structure at {target}")

    # Clean up any leftover nested directories
    for item in DATA_DIR.iterdir():
        if item.is_dir() and item.name not in expected_dirs:
            shutil.rmtree(item)

    print("\n" + "=" * 60)
    print("  Dataset ready!")
    print(f"  Location: {DATA_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    download_dataset()
