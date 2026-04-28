"""
Pothole Patrol: Infrastructure AI — Gradio Web UI
===================================================
Professional web interface for real-time pothole detection and segmentation.
Loads a fine-tuned Mask R-CNN model and overlays detection results on uploaded
road images.

Features:
    - Semi-transparent red mask overlay on detected potholes
    - Bounding boxes with confidence scores
    - Adjustable confidence threshold
    - Resolution-aware Asphalt Volume Calculator with repair estimation
    - Clean, professional Gradio interface

Usage:
    python app.py
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from PIL import Image

import gradio as gr

# ===========================================================================
# Configuration
# ===========================================================================
WEIGHTS_PATH = str(Path(__file__).parent / "pothole_maskrcnn.pth")
NUM_CLASSES = 2  # Background + Pothole
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Visualization settings
MASK_COLOR = (0, 0, 255)       # Red in BGR
MASK_ALPHA = 0.45              # Transparency for mask overlay
BOX_COLOR = (0, 50, 255)      # Deep red-orange for bounding box
BOX_THICKNESS = 3
FONT_SCALE = 0.7
FONT_THICKNESS = 2
LABEL_BG_COLOR = (0, 50, 255)
LABEL_TEXT_COLOR = (255, 255, 255)

# Asphalt Volume Calculator constants
ASPHALT_DENSITY_KG_M3 = 2400   # Standard hot-mix asphalt density
BAG_WEIGHT_KG = 22.5            # Standard 50 lb / 22.5 kg bag
DEFAULT_FRAME_WIDTH_M = 3.0    # Assumed visible road width (standard lane)


# ===========================================================================
# Model Loading
# ===========================================================================
def load_model():
    """Load the fine-tuned Mask R-CNN model."""
    print(f"🧠 Loading model from: {WEIGHTS_PATH}")
    print(f"📍 Device: {DEVICE}")

    # Build model architecture (same as training)
    model = maskrcnn_resnet50_fpn(weights=None)

    # Replace heads
    in_features_box = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features_box, NUM_CLASSES)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, NUM_CLASSES)

    # Load trained weights
    if not os.path.exists(WEIGHTS_PATH):
        print(f"⚠️  Weights file not found: {WEIGHTS_PATH}")
        print("   The model will use random weights. Train first with: python train.py")
    else:
        state_dict = torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state_dict)
        print("   ✓ Weights loaded successfully.")

    model.to(DEVICE)
    model.eval()
    return model


# ===========================================================================
# Inference & Visualization
# ===========================================================================
def run_inference(model, image_np, confidence_threshold=0.5, depth_cm=5.0,
                  frame_width_m=3.0):
    """
    Run Mask R-CNN inference on an image.

    Args:
        model: Trained Mask R-CNN model.
        image_np: Input image as numpy array (H, W, 3) RGB.
        confidence_threshold: Minimum confidence score for detections.
        depth_cm: Estimated pothole depth in centimeters.
        frame_width_m: Real-world width the image frame covers (meters).

    Returns:
        result_image: Annotated image as numpy array (H, W, 3) RGB.
        detection_info: String with detection summary.
        repair_estimate: String with asphalt repair estimate.
    """
    # Prepare image tensor
    image_tensor = torch.as_tensor(image_np, dtype=torch.float32).permute(2, 0, 1) / 255.0
    image_tensor = image_tensor.to(DEVICE)

    # Run inference
    with torch.no_grad():
        predictions = model([image_tensor])

    pred = predictions[0]
    boxes = pred["boxes"].cpu().numpy()
    scores = pred["scores"].cpu().numpy()
    labels = pred["labels"].cpu().numpy()
    masks = pred["masks"].cpu().numpy()  # Shape: [N, 1, H, W]

    # Filter by confidence threshold
    keep = scores >= confidence_threshold
    boxes = boxes[keep]
    scores = scores[keep]
    labels = labels[keep]
    masks = masks[keep]

    # Draw on image (work in BGR for OpenCV)
    result = cv2.cvtColor(image_np.copy(), cv2.COLOR_RGB2BGR)

    num_potholes = 0
    total_area_pixels = 0  # Accumulate mask pixel count for volume calc

    for i in range(len(boxes)):
        if labels[i] != 1:  # Only draw potholes
            continue

        num_potholes += 1
        score = scores[i]
        box = boxes[i].astype(int)
        mask = (masks[i, 0] > 0.5).astype(np.uint8)  # Binarize mask

        # ---- Accumulate area for asphalt calculator ----
        total_area_pixels += int(np.count_nonzero(mask))

        # ---- Draw semi-transparent mask overlay ----
        colored_mask = np.zeros_like(result)
        colored_mask[mask == 1] = MASK_COLOR
        result = cv2.addWeighted(result, 1.0, colored_mask, MASK_ALPHA, 0)

        # ---- Draw mask contours for crisp edges ----
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, MASK_COLOR, 2)

        # ---- Draw bounding box ----
        x1, y1, x2, y2 = box
        cv2.rectangle(result, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS)

        # ---- Draw label with background ----
        label_text = f"Pothole {score:.0%}"
        (tw, th), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS
        )
        # Label background
        cv2.rectangle(
            result,
            (x1, y1 - th - baseline - 8),
            (x1 + tw + 8, y1),
            LABEL_BG_COLOR,
            -1,
        )
        # Label text
        cv2.putText(
            result,
            label_text,
            (x1 + 4, y1 - baseline - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE,
            LABEL_TEXT_COLOR,
            FONT_THICKNESS,
        )

    # Convert back to RGB
    result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

    # Build detection summary
    if num_potholes == 0:
        info = "✅ No potholes detected in this image."
    else:
        info = f"🚧 **{num_potholes} pothole{'s' if num_potholes > 1 else ''}** detected!\n\n"
        info += "| # | Confidence | Location (x₁, y₁, x₂, y₂) |\n"
        info += "|---|-----------|----------------------------|\n"
        for i in range(len(boxes)):
            if labels[i] == 1:
                box = boxes[i].astype(int)
                info += f"| {i+1} | {scores[i]:.1%} | ({box[0]}, {box[1]}, {box[2]}, {box[3]}) |\n"

    # ================================================================
    # Resolution-Aware Asphalt Volume Calculator
    # ================================================================
    # Derive real-world pixel size from image resolution & frame width
    img_width_px = image_np.shape[1]  # horizontal pixel count
    pixel_width_m = frame_width_m / img_width_px
    pixel_area_m2 = pixel_width_m ** 2

    if num_potholes == 0:
        repair_estimate = "✅ No repair needed — no potholes detected."
    else:
        # 1. Convert pixel area → m² using resolution-aware scale
        area_sqm = total_area_pixels * pixel_area_m2

        # 2. Depth in metres
        depth_m = depth_cm / 100.0

        # 3. Volume (m³)
        volume_m3 = area_sqm * depth_m

        # 4. Asphalt mass
        asphalt_kg = volume_m3 * ASPHALT_DENSITY_KG_M3

        # 5. Number of standard bags (22.5 kg / 50 lb each)
        num_bags = asphalt_kg / BAG_WEIGHT_KG

        repair_estimate = (
            f"🛠️  Repair Estimate  (Resolution-Aware)\n"
            f"{'─' * 44}\n"
            f"Image resolution  : {img_width_px} × {image_np.shape[0]} px\n"
            f"Frame width       : {frame_width_m:.1f} m  →  1 px ≈ {pixel_width_m * 100:.3f} cm\n"
            f"Pixel area        : {pixel_area_m2:.6f} m²/px\n"
            f"{'─' * 44}\n"
            f"Potholes detected : {num_potholes}\n"
            f"Total mask area   : {total_area_pixels:,} px  →  {area_sqm:,.4f} m²\n"
            f"Estimated depth   : {depth_cm:.1f} cm  ({depth_m:.3f} m)\n"
            f"Fill volume       : {volume_m3:,.6f} m³\n"
            f"{'─' * 44}\n"
            f"Asphalt required  : {asphalt_kg:,.2f} kg\n"
            f"≈ {num_bags:,.1f} bags  (22.5 kg / 50 lb each)\n"
            f"{'─' * 44}\n"
            f"ℹ️  Density = {ASPHALT_DENSITY_KG_M3} kg/m³.  Scale adapts to image resolution."
        )

    return result, info, repair_estimate


# ===========================================================================
# Gradio Interface
# ===========================================================================
def predict(image, confidence, depth_cm, frame_width_m):
    """Gradio prediction function."""
    if image is None:
        return None, "⚠️ Please upload an image.", ""

    # Gradio provides PIL Image or numpy array
    if isinstance(image, Image.Image):
        image_np = np.array(image)
    else:
        image_np = image

    # Ensure RGB
    if len(image_np.shape) == 2:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)
    elif image_np.shape[2] == 4:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2RGB)

    result_image, detection_info, repair_estimate = run_inference(
        MODEL, image_np, confidence, depth_cm, frame_width_m
    )
    return result_image, detection_info, repair_estimate


def build_interface():
    """Build the Gradio web interface with a Construction / Civil Engineering theme."""

    # ------------------------------------------------------------------
    # Custom CSS — Asphalt Dark Gray + Safety Orange + Warning Yellow
    # ------------------------------------------------------------------
    custom_css = """
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;700;800;900&family=JetBrains+Mono:wght@400;600&display=swap');

    /* ── Global ── */
    .gradio-container {
        font-family: 'Outfit', 'Inter', 'Segoe UI', sans-serif !important;
        max-width: 1280px !important;
        margin: auto !important;
        background: #1a1a1a !important;
    }
    .dark .gradio-container { background: #1a1a1a !important; }

    /* ── Header card ── */
    #header-block {
        background: linear-gradient(145deg, #232323 0%, #1a1a1a 100%);
        border: 2px solid #FF5F15;
        border-radius: 14px;
        padding: 28px 20px 0 20px;
        margin-bottom: 6px;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    #header-block h1 {
        font-family: 'Outfit', sans-serif;
        font-weight: 900;
        font-size: 2.5em;
        letter-spacing: 2px;
        color: #FF5F15;
        text-shadow: 0 0 18px rgba(255,95,21,0.35);
        margin: 0;
    }
    #header-block .subtitle {
        font-size: 1.05em;
        color: #b0b0b0;
        margin-top: 6px;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    /* ── Hazard stripe bar ── */
    .hazard-stripe {
        height: 18px;
        margin-top: 18px;
        background: repeating-linear-gradient(
            -45deg,
            #FFD600,
            #FFD600 18px,
            #1a1a1a 18px,
            #1a1a1a 36px
        );
        border-radius: 0 0 12px 12px;
    }

    /* ── Column panels ── */
    .panel-input, .panel-output {
        background: #232323 !important;
        border: 1px solid #333 !important;
        border-radius: 12px !important;
        padding: 18px !important;
    }
    .panel-input { border-top: 3px solid #FF5F15 !important; }
    .panel-output { border-top: 3px solid #FFD600 !important; }

    /* ── Section headers ── */
    .section-title {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        font-size: 1.15em;
        color: #e0e0e0;
        letter-spacing: 1px;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .section-title .icon { color: #FF5F15; }
    .section-title-output .icon { color: #FFD600; }

    /* ── Primary (Safety Orange) button ── */
    .orange-btn {
        background: linear-gradient(135deg, #FF5F15 0%, #e04e00 100%) !important;
        border: none !important;
        color: #fff !important;
        font-family: 'Outfit', sans-serif !important;
        font-weight: 800 !important;
        font-size: 1.15em !important;
        letter-spacing: 1.5px !important;
        text-transform: uppercase !important;
        border-radius: 10px !important;
        padding: 14px 0 !important;
        transition: all 0.25s ease !important;
        box-shadow: 0 4px 18px rgba(255,95,21,0.25) !important;
        margin-top: 10px !important;
    }
    .orange-btn:hover {
        background: linear-gradient(135deg, #ff7633 0%, #FF5F15 100%) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 28px rgba(255,95,21,0.45) !important;
    }

    /* ── Accordion ── */
    .gr-accordion {
        background: #1f1f1f !important;
        border: 1px solid #333 !important;
        border-radius: 10px !important;
    }
    .gr-accordion > .label-wrap {
        color: #FFD600 !important;
        font-weight: 700 !important;
        letter-spacing: 0.5px !important;
    }

    /* ── Slider tracks ── */
    input[type=range]::-webkit-slider-runnable-track {
        background: #333 !important;
    }
    input[type=range]::-webkit-slider-thumb {
        background: #FF5F15 !important;
    }

    /* ── Repair estimate textbox (receipt look) ── */
    #repair-box textarea {
        font-family: 'JetBrains Mono', 'Consolas', monospace !important;
        font-size: 0.92em !important;
        line-height: 1.6 !important;
        color: #FFD600 !important;
        background: #181818 !important;
        border: 1px dashed #444 !important;
        border-radius: 8px !important;
        padding: 14px !important;
    }

    /* ── Detection summary markdown ── */
    #detection-summary {
        color: #d4d4d4 !important;
        font-size: 0.95em !important;
    }
    #detection-summary strong, #detection-summary b {
        color: #FF5F15 !important;
    }
    #detection-summary table {
        width: 100%;
        border-collapse: collapse;
    }
    #detection-summary th, #detection-summary td {
        border: 1px solid #444;
        padding: 6px 10px;
        text-align: center;
        color: #ccc;
    }
    #detection-summary th {
        background: #2a2a2a;
        color: #FFD600;
        font-weight: 700;
    }

    /* ── Image upload area ── */
    .gr-image, .gr-image .image-container {
        border-radius: 10px !important;
        border: 1px solid #444 !important;
    }

    /* ── Footer ── */
    #footer-block {
        text-align: center;
        color: #666;
        font-size: 0.82em;
        padding: 12px 0 2px 0;
        border-top: 1px solid #333;
        margin-top: 10px;
    }
    #footer-block strong { color: #FF5F15; }
    """

    # ------------------------------------------------------------------
    # Build the Blocks layout
    # ------------------------------------------------------------------
    with gr.Blocks(
        title="Pothole Patrol: Infrastructure AI",
        theme=gr.themes.Base(
            primary_hue=gr.themes.Color(
                c50="#fff4ed", c100="#ffe6d5", c200="#ffc9a6",
                c300="#ffa76c", c400="#ff7f33", c500="#FF5F15",
                c600="#e04e00", c700="#b83d00", c800="#933200",
                c900="#7a2b00", c950="#431300",
            ),
            secondary_hue="yellow",
            neutral_hue=gr.themes.Color(
                c50="#fafafa", c100="#f0f0f0", c200="#e0e0e0",
                c300="#b0b0b0", c400="#888", c500="#666",
                c600="#555", c700="#444", c800="#333",
                c900="#232323", c950="#1a1a1a",
            ),
            font=gr.themes.GoogleFont("Outfit"),
            font_mono=gr.themes.GoogleFont("JetBrains Mono"),
        ).set(
            body_background_fill="#1a1a1a",
            body_background_fill_dark="#1a1a1a",
            block_background_fill="#232323",
            block_background_fill_dark="#232323",
            block_label_text_color="#b0b0b0",
            block_title_text_color="#e0e0e0",
            input_background_fill="#1f1f1f",
            input_background_fill_dark="#1f1f1f",
            button_primary_background_fill="#FF5F15",
            button_primary_background_fill_dark="#FF5F15",
            button_primary_text_color="#ffffff",
            border_color_primary="#FF5F15",
        ),
        css=custom_css,
    ) as demo:

        # ── HEADER ──
        gr.HTML(
            """
            <div id="header-block">
                <h1>🚧 POTHOLE PATROL: INFRASTRUCTURE AI 🚧</h1>
                <p class="subtitle">Real-Time Pavement Defect Detection &amp; Repair Estimation · Powered by Mask R-CNN</p>
                <div class="hazard-stripe"></div>
            </div>
            """
        )

        with gr.Row(equal_height=False):
            # ============================================================
            # LEFT COLUMN — Input
            # ============================================================
            with gr.Column(scale=1, elem_classes="panel-input"):
                gr.HTML('<p class="section-title"><span class="icon">▶</span> UPLOAD ROAD IMAGE</p>')
                input_image = gr.Image(
                    label="Road Image",
                    type="numpy",
                    sources=["upload", "clipboard"],
                    height=380,
                )

                with gr.Accordion("⚙️  Engineering Parameters", open=True):
                    confidence_slider = gr.Slider(
                        minimum=0.1,
                        maximum=0.95,
                        value=0.5,
                        step=0.05,
                        label="🎯 Confidence Threshold",
                        info="Higher → fewer but more reliable detections",
                    )
                    frame_width_slider = gr.Slider(
                        minimum=1,
                        maximum=10,
                        value=3.0,
                        step=0.1,
                        label="📐 Visible Frame Width (m)",
                        info="Real-world width of the captured scene (≈ 3 m for a standard lane)",
                    )
                    depth_slider = gr.Slider(
                        minimum=1,
                        maximum=30,
                        value=5,
                        step=0.5,
                        label="📏 Estimated Depth (cm)",
                        info="Average pothole depth for fill-volume calculation",
                    )

                detect_btn = gr.Button(
                    "🚧  RUN DIAGNOSTICS",
                    variant="primary",
                    size="lg",
                    elem_classes="orange-btn",
                )

            # ============================================================
            # RIGHT COLUMN — Output
            # ============================================================
            with gr.Column(scale=1, elem_classes="panel-output"):
                gr.HTML('<p class="section-title section-title-output"><span class="icon">◉</span> DIAGNOSTIC RESULTS</p>')
                output_image = gr.Image(
                    label="Annotated Result",
                    type="numpy",
                    height=380,
                )
                detection_info = gr.Markdown(
                    value="*Upload an image and press* **Run Diagnostics** *to begin inspection.*",
                    elem_id="detection-summary",
                )
                repair_estimate = gr.Textbox(
                    label="🛠️ ASPHALT REPAIR ESTIMATE",
                    lines=11,
                    interactive=False,
                    placeholder="Repair estimate will appear here after detection…",
                    elem_id="repair-box",
                )

        # ── Wire up the button ──
        detect_btn.click(
            fn=predict,
            inputs=[input_image, confidence_slider, depth_slider, frame_width_slider],
            outputs=[output_image, detection_info, repair_estimate],
        )

        # ── Also trigger on image upload ──
        input_image.change(
            fn=predict,
            inputs=[input_image, confidence_slider, depth_slider, frame_width_slider],
            outputs=[output_image, detection_info, repair_estimate],
        )

        # ── Footer ──
        gr.HTML(
            """
            <div id="footer-block">
                <strong>POTHOLE PATROL</strong> · Built with PyTorch &amp; Gradio · Mask R-CNN (ResNet-50 FPN)
                <br>University Final Project · 2026
            </div>
            """
        )

    return demo


# ===========================================================================
# Main
# ===========================================================================
print("=" * 60)
print("  POTHOLE PATROL — Infrastructure AI")
print("=" * 60)

MODEL = load_model()

if __name__ == "__main__":
    demo = build_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        show_error=True,
    )
