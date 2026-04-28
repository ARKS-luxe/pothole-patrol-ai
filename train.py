"""
Pothole Patrol - Training Script (Prototype Mode)
===================================================
Fine-tunes a pre-trained Mask R-CNN (ResNet-50 FPN backbone) to detect and
segment potholes in road images.

Key settings for 24-hour prototype:
    - Max 5 epochs
    - Batch size = 2 (GPU-friendly)
    - SGD optimizer with momentum
    - Saves weights to pothole_maskrcnn.pth

Usage:
    python train.py
"""

import os
import sys
import time
import datetime
from pathlib import Path

import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torch.utils.data import DataLoader

from dataset import PotholeDataset, collate_fn


# ===========================================================================
# Configuration
# ===========================================================================
CONFIG = {
    "data_dir": str(Path(__file__).parent / "data"),
    "output_weights": str(Path(__file__).parent / "pothole_maskrcnn.pth"),
    "num_classes": 2,           # Background + Pothole
    "num_epochs": 5,            # Prototype: fast training
    "batch_size": 2,
    "learning_rate": 0.005,
    "momentum": 0.9,
    "weight_decay": 0.0005,
    "lr_step_size": 3,
    "lr_gamma": 0.1,
    "num_workers": 2,           # DataLoader workers (set to 0 if issues on Windows)
    "print_freq": 10,           # Print loss every N batches
}


def get_model(num_classes):
    """
    Load a pre-trained Mask R-CNN and modify the heads for our number of classes.

    Args:
        num_classes (int): Number of output classes (including background).

    Returns:
        model: Modified Mask R-CNN model.
    """
    # Load pre-trained Mask R-CNN with ResNet-50 FPN backbone
    model = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)

    # ---- Replace the box predictor head ----
    in_features_box = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features_box, num_classes)

    # ---- Replace the mask predictor head ----
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask, hidden_layer, num_classes
    )

    return model


def train_one_epoch(model, optimizer, data_loader, device, epoch, print_freq=10):
    """Train the model for one epoch."""
    model.train()

    total_loss = 0.0
    num_batches = 0

    for batch_idx, (images, targets) in enumerate(data_loader):
        # Move data to device
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # Skip batches with no annotations
        valid = True
        for t in targets:
            if len(t["boxes"]) == 0:
                valid = False
                break
        if not valid:
            continue

        # Forward pass — Mask R-CNN returns losses in training mode
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        # Backward pass
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()
        num_batches += 1

        if (batch_idx + 1) % print_freq == 0:
            avg_loss = total_loss / num_batches
            loss_str = "  ".join(f"{k}: {v.item():.4f}" for k, v in loss_dict.items())
            print(
                f"  [Epoch {epoch+1}] Batch {batch_idx+1}/{len(data_loader)} | "
                f"Loss: {losses.item():.4f} | Avg: {avg_loss:.4f} | {loss_str}"
            )

    avg_loss = total_loss / max(num_batches, 1)
    return avg_loss


@torch.no_grad()
def evaluate(model, data_loader, device):
    """Quick evaluation — compute average loss on validation set."""
    model.train()  # Keep in train mode to compute losses
    total_loss = 0.0
    num_batches = 0

    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        valid = True
        for t in targets:
            if len(t["boxes"]) == 0:
                valid = False
                break
        if not valid:
            continue

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        total_loss += losses.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


def main():
    print("=" * 70)
    print("  POTHOLE PATROL — Training Script (Prototype Mode)")
    print("=" * 70)

    # ------------------------------------------------------------------
    # Device setup
    # ------------------------------------------------------------------
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"\n📍 Device: {device}")
    if device.type == "cuda":
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    # ------------------------------------------------------------------
    # Datasets & DataLoaders
    # ------------------------------------------------------------------
    print(f"\n📂 Loading datasets from: {CONFIG['data_dir']}")

    train_dataset = PotholeDataset(
        root_dir=CONFIG["data_dir"],
        split="train",
        transforms=None,  # Images are already augmented in this dataset
    )
    valid_dataset = PotholeDataset(
        root_dir=CONFIG["data_dir"],
        split="valid",
        transforms=None,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=CONFIG["num_workers"],
        collate_fn=collate_fn,
        pin_memory=True if device.type == "cuda" else False,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        collate_fn=collate_fn,
        pin_memory=True if device.type == "cuda" else False,
    )

    print(f"   Train: {len(train_dataset)} images ({len(train_loader)} batches)")
    print(f"   Valid: {len(valid_dataset)} images ({len(valid_loader)} batches)")

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    print(f"\n🧠 Building Mask R-CNN (num_classes={CONFIG['num_classes']})...")
    model = get_model(CONFIG["num_classes"])
    model.to(device)
    print("   ✓ Model loaded and heads modified.")

    # ------------------------------------------------------------------
    # Optimizer & Scheduler
    # ------------------------------------------------------------------
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params,
        lr=CONFIG["learning_rate"],
        momentum=CONFIG["momentum"],
        weight_decay=CONFIG["weight_decay"],
    )
    lr_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=CONFIG["lr_step_size"],
        gamma=CONFIG["lr_gamma"],
    )

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    print(f"\n🚀 Starting training for {CONFIG['num_epochs']} epochs...\n")
    best_val_loss = float("inf")

    for epoch in range(CONFIG["num_epochs"]):
        epoch_start = time.time()

        # Train
        train_loss = train_one_epoch(
            model, optimizer, train_loader, device, epoch,
            print_freq=CONFIG["print_freq"],
        )

        # Validation
        val_loss = evaluate(model, valid_loader, device)

        # Step scheduler
        lr_scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        epoch_time = time.time() - epoch_start
        print(
            f"\n  ✅ Epoch {epoch+1}/{CONFIG['num_epochs']} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"LR: {current_lr:.6f} | Time: {datetime.timedelta(seconds=int(epoch_time))}"
        )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), CONFIG["output_weights"])
            print(f"  💾 Best model saved to: {CONFIG['output_weights']}")

        print("-" * 70)

    # Always save final model
    torch.save(model.state_dict(), CONFIG["output_weights"])
    print(f"\n{'=' * 70}")
    print(f"  Training complete!")
    print(f"  Final weights saved to: {CONFIG['output_weights']}")
    print(f"  Best validation loss:   {best_val_loss:.4f}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
