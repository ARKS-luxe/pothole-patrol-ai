"""
Pothole Patrol - Model Evaluation Script
==========================================
Loads the trained Mask R-CNN weights and evaluates detection performance on the
validation split using standard instance-segmentation metrics.

Metrics computed (at IoU >= 0.5):
    - Precision   -- Of all predicted potholes, what fraction are correct?
    - Recall      -- Of all real potholes, what fraction did we find?
    - F1 Score    -- Harmonic mean of Precision and Recall
    - Mean IoU    -- Average IoU of matched (TP) predictions

Outputs:
    - Terminal report with per-image breakdown
    - evaluation_metrics.png -- presentation-ready bar chart

Usage:
    python evaluate.py
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend -- safe on headless systems
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from dataset import PotholeDataset, collate_fn


# ===========================================================================
# Configuration
# ===========================================================================
DATA_DIR      = str(Path(__file__).parent / "data")
WEIGHTS_PATH  = str(Path(__file__).parent / "pothole_maskrcnn.pth")
OUTPUT_CHART  = str(Path(__file__).parent / "evaluation_metrics.png")
NUM_CLASSES   = 2          # Background + Pothole
IOU_THRESHOLD = 0.5        # Minimum IoU to count as a True Positive
CONF_THRESHOLD = 0.5       # Minimum confidence for predictions
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===========================================================================
# Model Loading (mirrors app.py / train.py architecture)
# ===========================================================================
def load_model():
    """Load the fine-tuned Mask R-CNN model."""
    model = maskrcnn_resnet50_fpn(weights=None)

    in_features_box = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features_box, NUM_CLASSES)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, NUM_CLASSES)

    if not os.path.exists(WEIGHTS_PATH):
        print(f"[ERROR] Weights not found: {WEIGHTS_PATH}")
        print("   Train the model first:  python train.py")
        sys.exit(1)

    state_dict = torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


# ===========================================================================
# IoU Calculation
# ===========================================================================
def compute_mask_iou(mask_a, mask_b):
    """
    Compute IoU between two binary masks (numpy uint8 arrays).

    Args:
        mask_a: np.ndarray (H, W), values {0, 1}
        mask_b: np.ndarray (H, W), values {0, 1}

    Returns:
        float: Intersection over Union
    """
    intersection = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    if union == 0:
        return 0.0
    return float(intersection) / float(union)


# ===========================================================================
# Match Predictions to Ground Truth
# ===========================================================================
def match_predictions(pred_masks, gt_masks, iou_threshold=0.5):
    """
    Greedy matching of predicted masks to ground-truth masks.

    Returns:
        tp: int -- number of true positives
        fp: int -- number of false positives
        fn: int -- number of false negatives (missed ground truths)
        matched_ious: list[float] -- IoU for each TP pair
    """
    num_preds = len(pred_masks)
    num_gts = len(gt_masks)

    if num_preds == 0 and num_gts == 0:
        return 0, 0, 0, []
    if num_preds == 0:
        return 0, 0, num_gts, []
    if num_gts == 0:
        return 0, num_preds, 0, []

    # Build full IoU matrix: [num_preds x num_gts]
    iou_matrix = np.zeros((num_preds, num_gts), dtype=np.float64)
    for i, pm in enumerate(pred_masks):
        for j, gm in enumerate(gt_masks):
            iou_matrix[i, j] = compute_mask_iou(pm, gm)

    # Greedy matching: pick highest IoU pairs first
    matched_preds = set()
    matched_gts = set()
    matched_ious = []

    # Flatten and sort by descending IoU
    indices = np.dstack(np.unravel_index(
        np.argsort(-iou_matrix, axis=None), iou_matrix.shape
    ))[0]

    for pi, gi in indices:
        if pi in matched_preds or gi in matched_gts:
            continue
        iou_val = iou_matrix[pi, gi]
        if iou_val < iou_threshold:
            break  # Remaining are all lower
        matched_preds.add(pi)
        matched_gts.add(gi)
        matched_ious.append(iou_val)

    tp = len(matched_ious)
    fp = num_preds - tp
    fn = num_gts - tp

    return tp, fp, fn, matched_ious


# ===========================================================================
# Main Evaluation Loop
# ===========================================================================
def evaluate():
    print("=" * 70)
    print("  POTHOLE PATROL -- Model Evaluation")
    print("=" * 70)

    # ---- Load model ----
    print(f"\n[MODEL] Loading from: {WEIGHTS_PATH}")
    print(f"[DEVICE] {DEVICE}")
    model = load_model()
    print("   OK Model loaded.\n")

    # ---- Load validation dataset ----
    print(f"[DATA] Loading validation set from: {DATA_DIR}")
    val_dataset = PotholeDataset(root_dir=DATA_DIR, split="valid")
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,  # One image at a time for clean per-image metrics
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )
    print(f"   {len(val_dataset)} validation images\n")

    # ---- Run inference on every validation image ----
    print(f"[EVAL] Running inference (confidence >= {CONF_THRESHOLD}, IoU threshold >= {IOU_THRESHOLD})...\n")

    total_tp = 0
    total_fp = 0
    total_fn = 0
    all_matched_ious = []

    start_time = time.time()

    for idx, (images, targets) in enumerate(val_loader):
        # Move image to device
        image = images[0].to(DEVICE)
        target = targets[0]

        # Ground-truth masks (numpy, binary)
        gt_masks_tensor = target["masks"]  # [N_gt, H, W]
        gt_masks = [gt_masks_tensor[i].numpy() for i in range(gt_masks_tensor.shape[0])]

        # Run prediction
        with torch.no_grad():
            predictions = model([image])

        pred = predictions[0]
        scores = pred["scores"].cpu().numpy()
        labels = pred["labels"].cpu().numpy()
        masks = pred["masks"].cpu().numpy()    # [N, 1, H, W]

        # Filter: confidence threshold + pothole class only
        keep = (scores >= CONF_THRESHOLD) & (labels == 1)
        masks = masks[keep]

        # Binarize predicted masks
        pred_masks = [(m[0] > 0.5).astype(np.uint8) for m in masks]

        # Match predictions to ground truth
        tp, fp, fn, matched_ious = match_predictions(
            pred_masks, gt_masks, iou_threshold=IOU_THRESHOLD
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn
        all_matched_ious.extend(matched_ious)

        # Per-image log
        n_pred = len(pred_masks)
        n_gt = len(gt_masks)
        img_name = val_dataset.image_files[idx].name
        avg_iou = np.mean(matched_ious) if matched_ious else 0.0
        status = "[OK]" if (fp == 0 and fn == 0 and tp > 0) else ("[..]") if tp > 0 else "[XX]"
        print(
            f"  {status} [{idx+1:>3}/{len(val_dataset)}] {img_name:<30s}  "
            f"GT={n_gt}  Pred={n_pred}  TP={tp}  FP={fp}  FN={fn}  "
            f"AvgIoU={avg_iou:.3f}"
        )

    elapsed = time.time() - start_time

    # ---- Compute aggregate metrics ----
    precision = total_tp / max(total_tp + total_fp, 1)
    recall    = total_tp / max(total_tp + total_fn, 1)
    f1_score  = (2 * precision * recall) / max(precision + recall, 1e-9)
    mean_iou  = np.mean(all_matched_ious) if all_matched_ious else 0.0

    # ---- Print summary ----
    print(f"\n{'=' * 70}")
    print(f"  EVALUATION RESULTS  (IoU threshold = {IOU_THRESHOLD})")
    print(f"{'=' * 70}")
    print(f"  Images evaluated   : {len(val_dataset)}")
    print(f"  Total GT potholes  : {total_tp + total_fn}")
    print(f"  Total predictions  : {total_tp + total_fp}")
    print(f"{'-' * 70}")
    print(f"  True Positives     : {total_tp}")
    print(f"  False Positives    : {total_fp}")
    print(f"  False Negatives    : {total_fn}")
    print(f"{'-' * 70}")
    print(f"  Precision          : {precision:.4f}  ({precision:.1%})")
    print(f"  Recall             : {recall:.4f}  ({recall:.1%})")
    print(f"  F1 Score           : {f1_score:.4f}  ({f1_score:.1%})")
    print(f"  Mean IoU (TP only) : {mean_iou:.4f}  ({mean_iou:.1%})")
    print(f"{'-' * 70}")
    print(f"  Inference time     : {elapsed:.1f}s  ({elapsed / len(val_dataset):.2f}s / image)")
    print(f"{'=' * 70}")

    # ==================================================================
    # Generate Presentation-Ready Bar Chart
    # ==================================================================
    generate_chart(precision, recall, f1_score, mean_iou)

    print(f"\n[DONE] Evaluation complete.  Chart saved to: {OUTPUT_CHART}")


# ===========================================================================
# Chart Generation
# ===========================================================================
def generate_chart(precision, recall, f1_score, mean_iou):
    """Create a polished, presentation-ready bar chart of the evaluation metrics."""

    metrics = ["Precision", "Recall", "F1 Score", "Mean IoU"]
    values = [precision, recall, f1_score, mean_iou]

    # ---- Color palette (red-to-orange gradient, matching the Pothole Patrol brand) ----
    colors = ["#e63946", "#d62828", "#f77f00", "#fcbf49"]
    edge_colors = ["#b5202c", "#a31f1f", "#c56400", "#d9a030"]

    # ---- Figure setup ----
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    # ---- Draw bars ----
    bars = ax.bar(
        metrics, values,
        color=colors,
        edgecolor=edge_colors,
        linewidth=1.5,
        width=0.55,
        zorder=3,
    )

    # ---- Value labels on top of each bar ----
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.02,
            f"{val:.1%}",
            ha="center", va="bottom",
            fontsize=16, fontweight="bold",
            color="white",
        )

    # ---- Axes formatting ----
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=14, color="#94a3b8", labelpad=12)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.2))

    ax.tick_params(axis="x", colors="#e2e8f0", labelsize=13)
    ax.tick_params(axis="y", colors="#64748b", labelsize=11)

    # ---- Grid ----
    ax.yaxis.grid(True, linestyle="--", alpha=0.2, color="#64748b")
    ax.set_axisbelow(True)

    # ---- Spines ----
    for spine in ax.spines.values():
        spine.set_visible(False)

    # ---- Title ----
    ax.set_title(
        "Pothole Patrol -- Model Evaluation Metrics",
        fontsize=18, fontweight="bold", color="white",
        pad=20,
    )

    # ---- Subtitle / annotation ----
    fig.text(
        0.5, 0.01,
        f"Mask R-CNN (ResNet-50 FPN)  |  IoU threshold >= {IOU_THRESHOLD}  |  Confidence >= {CONF_THRESHOLD}",
        ha="center", fontsize=10, color="#64748b",
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(OUTPUT_CHART, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"\n[CHART] Saved to: {OUTPUT_CHART}")


# ===========================================================================
# Entry Point
# ===========================================================================
if __name__ == "__main__":
    evaluate()
