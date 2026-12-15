
import sys
import torch
import cv2
import numpy as np
import easyocr
from ultralytics import YOLO

print("=== PARKONIC AI ENVIRONMENT ===")

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("MPS available:", torch.backends.mps.is_available())
print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)

print("EasyOCR: OK")
print("YOLO: OK")

print("===============================")
