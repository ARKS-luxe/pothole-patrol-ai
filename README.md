# 🛣️ Pothole Patrol: Infrastructure AI

A deep learning system for detecting and segmenting potholes in road images using **Mask R-CNN** (ResNet-50 FPN backbone) with a professional **Gradio** web interface.

> **University Final Project** — Built in under 24 hours as a rapid prototype.

---

## 📁 Project Structure

```
Pothole Patrol/
├── app.py                 # Gradio web UI for inference
├── train.py               # Training script (5-epoch prototype)
├── dataset.py             # PyTorch Dataset class (YOLO → Mask R-CNN format)
├── download_dataset.py    # Kaggle dataset downloader
├── setup_env.bat          # One-click environment setup (Windows)
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── pothole_maskrcnn.pth   # Trained weights (generated after training)
└── data/                  # Dataset (generated after download)
    ├── train/
    │   ├── images/
    │   └── labels/
    └── valid/
        ├── images/
        └── labels/
```

---

## 🚀 Quick Start

### Step 1: Environment Setup

```bash
# Option A: Run the setup script (Windows)
setup_env.bat

# Option B: Manual installation
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### Step 2: Download Dataset

1. Get your Kaggle API token from https://www.kaggle.com/settings
2. Save `kaggle.json` to `C:\Users\<username>\.kaggle\kaggle.json`
3. Run:

```bash
python download_dataset.py
```

### Step 3: Train the Model

```bash
python train.py
```

Training runs for **5 epochs** and saves weights to `pothole_maskrcnn.pth`.

### Step 4: Launch the Web UI

```bash
python app.py
```

Open http://localhost:7860 in your browser.

---

## 🧠 Technical Details

| Component | Details |
|-----------|---------|
| **Model** | Mask R-CNN with ResNet-50 FPN backbone |
| **Pre-trained** | COCO weights (torchvision) |
| **Classes** | 2 (Background + Pothole) |
| **Dataset** | 780 images, YOLO polygon format → converted to instance masks |
| **Training** | 5 epochs, SGD (lr=0.005, momentum=0.9), StepLR scheduler |
| **Framework** | PyTorch + torchvision |
| **Web UI** | Gradio with custom theme |

### Dataset Pipeline
The dataset uses **YOLO polygon format** labels. The `PotholeDataset` class converts these to the exact format required by Mask R-CNN:
- Polygon coordinates → Binary instance masks via `cv2.fillPoly`
- Bounding boxes computed from mask extents
- Output: `{'boxes', 'labels', 'masks', 'area', 'iscrowd'}` dict

### Inference Pipeline
1. Image uploaded → normalized to [0,1] tensor
2. Mask R-CNN predicts boxes, masks, scores
3. Filtered by confidence threshold (adjustable slider)
4. Semi-transparent red masks + bounding boxes overlaid via OpenCV
5. Detection summary table displayed

---

## 📝 License

This project uses the [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) licensed dataset from Kaggle.

---

*Built with ❤️ using PyTorch, torchvision, OpenCV, and Gradio*
