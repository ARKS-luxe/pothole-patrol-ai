"""
Pothole Patrol - PyTorch Dataset Class
=======================================
Robust Dataset class that loads pothole images and their YOLO-format polygon
labels, converting them into the exact dictionary format required by
torchvision's Mask R-CNN model.

The dataset expects the following structure:
    data/
    ├── train/
    │   ├── images/
    │   │   ├── img001.jpg
    │   │   └── ...
    │   └── labels/
    │       ├── img001.txt
    │       └── ...
    └── valid/
        ├── images/
        └── labels/

YOLO segmentation label format (per line):
    <class_id> <x1> <y1> <x2> <y2> ... <xN> <yN>
    (normalized 0-1 polygon coordinates)
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import cv2
from pathlib import Path


class PotholeDataset(Dataset):
    """
    PyTorch Dataset for pothole instance segmentation.

    Converts YOLO polygon annotations into Mask R-CNN compatible format:
        {
            'boxes':  FloatTensor[N, 4]  — bounding boxes in [x1, y1, x2, y2]
            'labels': Int64Tensor[N]     — class labels (1 = pothole)
            'masks':  UInt8Tensor[N, H, W] — binary instance masks
        }
    """

    def __init__(self, root_dir, split="train", transforms=None):
        """
        Args:
            root_dir (str): Path to the data/ directory.
            split (str): 'train' or 'valid'.
            transforms: Optional albumentations or torchvision transforms.
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transforms = transforms

        self.images_dir = self.root_dir / split / "images"
        self.labels_dir = self.root_dir / split / "labels"

        if not self.images_dir.exists():
            raise FileNotFoundError(
                f"Images directory not found: {self.images_dir}\n"
                f"Run download_dataset.py first!"
            )

        # Collect image files with valid extensions
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        self.image_files = sorted([
            f for f in self.images_dir.iterdir()
            if f.suffix.lower() in valid_exts
        ])

        if len(self.image_files) == 0:
            raise RuntimeError(f"No images found in {self.images_dir}")

        print(f"[PotholeDataset] Loaded {len(self.image_files)} images from '{split}' split")

    def __len__(self):
        return len(self.image_files)

    def _parse_yolo_label(self, label_path, img_w, img_h):
        """
        Parse a YOLO segmentation label file.

        Returns:
            masks: list of np.ndarray binary masks, shape (H, W)
            boxes: list of [x1, y1, x2, y2] bounding boxes
            labels: list of class labels (always 1 for pothole)
        """
        masks = []
        boxes = []
        labels = []

        if not label_path.exists():
            return masks, boxes, labels

        with open(label_path, "r") as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 7:  # Need at least class_id + 3 points (6 coords)
                continue

            # class_id = int(parts[0])  # In this dataset, 0 = pothole
            coords = list(map(float, parts[1:]))

            # coords are pairs of (x, y) normalized to [0, 1]
            if len(coords) % 2 != 0:
                coords = coords[:-1]  # Drop last if odd

            # Convert normalized coords to pixel coords
            polygon = []
            for i in range(0, len(coords), 2):
                px = int(coords[i] * img_w)
                py = int(coords[i + 1] * img_h)
                polygon.append([px, py])

            polygon = np.array(polygon, dtype=np.int32)

            if len(polygon) < 3:
                continue

            # Create binary mask from polygon
            mask = np.zeros((img_h, img_w), dtype=np.uint8)
            cv2.fillPoly(mask, [polygon], 1)

            # Skip empty masks
            if mask.sum() == 0:
                continue

            # Compute bounding box from mask
            pos = np.where(mask)
            if len(pos[0]) == 0:
                continue

            y_min = int(np.min(pos[0]))
            y_max = int(np.max(pos[0]))
            x_min = int(np.min(pos[1]))
            x_max = int(np.max(pos[1]))

            # Ensure valid box (width & height > 0)
            if x_max <= x_min or y_max <= y_min:
                continue

            masks.append(mask)
            boxes.append([x_min, y_min, x_max, y_max])
            labels.append(1)  # 1 = pothole (0 is reserved for background in Mask R-CNN)

        return masks, boxes, labels

    def __getitem__(self, idx):
        """
        Returns:
            image: torch.FloatTensor [3, H, W] normalized to [0, 1]
            target: dict with 'boxes', 'labels', 'masks', 'image_id', 'area', 'iscrowd'
        """
        img_path = self.image_files[idx]

        # Load image
        image = Image.open(img_path).convert("RGB")
        img_w, img_h = image.size

        # Find corresponding label file
        label_name = img_path.stem + ".txt"
        label_path = self.labels_dir / label_name

        # Parse annotations
        masks, boxes, labels = self._parse_yolo_label(label_path, img_w, img_h)

        # Convert image to numpy for transforms
        image_np = np.array(image)

        # Apply transforms (albumentations)
        if self.transforms is not None:
            if len(masks) > 0:
                transformed = self.transforms(
                    image=image_np,
                    masks=masks,
                    bboxes=boxes,
                    class_labels=labels,
                )
                image_np = transformed["image"]
                masks = transformed["masks"]

                # Recompute boxes from transformed masks
                new_boxes = []
                new_masks = []
                new_labels = []
                for m, lbl in zip(masks, labels):
                    pos = np.where(m)
                    if len(pos[0]) == 0:
                        continue
                    y_min = int(np.min(pos[0]))
                    y_max = int(np.max(pos[0]))
                    x_min = int(np.min(pos[1]))
                    x_max = int(np.max(pos[1]))
                    if x_max <= x_min or y_max <= y_min:
                        continue
                    new_boxes.append([x_min, y_min, x_max, y_max])
                    new_masks.append(m)
                    new_labels.append(lbl)
                boxes = new_boxes
                masks = new_masks
                labels = new_labels
            else:
                transformed = self.transforms(image=image_np)
                image_np = transformed["image"]

        # Convert image to tensor: [H, W, C] -> [C, H, W], normalize to [0, 1]
        image_tensor = torch.as_tensor(image_np, dtype=torch.float32).permute(2, 0, 1) / 255.0

        # Build target dictionary
        if len(masks) > 0:
            boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
            masks_tensor = torch.as_tensor(np.array(masks), dtype=torch.uint8)
            area = (boxes_tensor[:, 3] - boxes_tensor[:, 1]) * (boxes_tensor[:, 2] - boxes_tensor[:, 0])
        else:
            # No annotations — empty tensors
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
            masks_tensor = torch.zeros((0, image_np.shape[0], image_np.shape[1]), dtype=torch.uint8)
            area = torch.zeros((0,), dtype=torch.float32)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "masks": masks_tensor,
            "image_id": torch.tensor([idx]),
            "area": area,
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
        }

        return image_tensor, target


def collate_fn(batch):
    """
    Custom collate function for Mask R-CNN.
    Each image can have a different number of objects, so we can't stack targets.
    """
    return tuple(zip(*batch))


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from pathlib import Path

    DATA_DIR = Path(__file__).parent / "data"
    dataset = PotholeDataset(root_dir=str(DATA_DIR), split="train")

    print(f"\nDataset size: {len(dataset)}")
    img, target = dataset[0]
    print(f"Image shape:  {img.shape}")
    print(f"Num objects:  {len(target['boxes'])}")
    print(f"Boxes:        {target['boxes']}")
    print(f"Labels:       {target['labels']}")
    print(f"Masks shape:  {target['masks'].shape}")
