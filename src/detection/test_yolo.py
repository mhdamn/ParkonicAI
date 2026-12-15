
import cv2
from ultralytics import YOLO
from pathlib import Path

# Load pretrained YOLO11 Nano
model = YOLO("yolo11n.pt")

# Input image
image_path = "dataset/samples/bus.jpg"


# Read original image
image = cv2.imread(image_path)

# Get image dimensions

height, width, channels = image.shape

print("\nOriginal Image Information:")
print("Width:", width)
print("Height:", height)
print("Channels:", channels)

# Run object detection
results = model.predict(
    source=image_path,
    conf=0.25,
    save=True,
    show=False
)

# Display detected objects
for result in results:
    for box in result.boxes:
        print("Class:", model.names[int(box.cls[0])])
        print("Confidence:", float(box.conf[0]))
        print("Coordinates:", box.xyxy[0].tolist())
        print("-------------------")

print("\nDetection completed!")
