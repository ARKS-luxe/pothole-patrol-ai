@echo off
echo ============================================
echo   Pothole Patrol - Environment Setup
echo ============================================
echo.

echo [1/3] Installing PyTorch with CUDA support...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

echo.
echo [2/3] Installing project dependencies...
pip install opencv-python albumentations gradio kaggle numpy Pillow matplotlib

echo.
echo [3/3] Verifying installation...
python -c "import torch; print(f'PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()}')"
python -c "import torchvision; print(f'TorchVision {torchvision.__version__}')"
python -c "import cv2; print(f'OpenCV {cv2.__version__}')"
python -c "import gradio; print(f'Gradio {gradio.__version__}')"

echo.
echo ============================================
echo   Setup Complete!
echo ============================================
pause
