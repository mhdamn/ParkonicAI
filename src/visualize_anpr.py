
import cv2
import json

from pathlib import Path

# Input files
IMAGE_PATH = "dataset/uae_samples/uae_car_01.jpg"
JSON_PATH = "dataset/uae_samples/anpr_output/anpr_results.json"

OUTPUT_PATH = "dataset/uae_samples/anpr_output/anpr_visualization.jpg"

# Load original image
image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

# Load ANPR results
with open(JSON_PATH, "r") as file:
    results = json.load(file)

for plate in results:

    x1, y1, x2, y2 = plate["coordinates"]

    detection_confidence = plate["detection_confidence"]

    # Filter weak detections
    if detection_confidence < 0.50:
        color = (0, 165, 255)  # Orange
    else:
        color = (0, 255, 0)   # Green

    # Draw bounding box
    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        3
    )

    # Prepare OCR label
    text_parts = [
        item["text"]
        for item in plate["ocr_results"]
        if item["confidence"] >= 0.50
    ]

    label = " ".join(text_parts) if text_parts else "Uncertain OCR"

    label += f" | YOLO: {detection_confidence:.2f}"

    # Draw label
    cv2.putText(
        image,
        label,
        (x1, max(y1 - 12, 25)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

# Save visualization
cv2.imwrite(OUTPUT_PATH, image)

print("ANPR visualization completed!")
print("Saved:", OUTPUT_PATH)
