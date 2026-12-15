import torch
import cv2
import numpy as np
import pandas as pd
import matplotlib
import easyocr
from ultralytics import YOLO

print("Parkonic AI Environment Check")
print("--------------------------------")
print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)
print("EasyOCR: Installed")
print("YOLO: Installed")
print("--------------------------------")
print("Environment ready!")