
import cv2
from ultralytics import YOLO
from pathlib import Path

# Load UAE number plate detection model
model = YOLO("models/plate_detection/uae_plate_yolov8n.pt")

# Read vehicle image
image_path = "dataset/uae_samples/uae_car_01.jpg"
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

# Run plate detection
results = model.predict(
    source=image,
    conf=0.25,
    verbose=False
)

# Output directory
output_dir = Path("dataset/uae_samples/cropped")
output_dir.mkdir(parents=True, exist_ok=True)

plate_count = 0

for result in results:
    for box in result.boxes:

        # Extract coordinates
        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        # Keep coordinates inside image boundaries
        height, width = image.shape[:2]

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(width, x2)
        y2 = min(height, y2)

        # Crop plate
        plate_image = image[y1:y2, x1:x2]

        if plate_image.size == 0:
            continue

        plate_count += 1

        # Save cropped plate
        output_path = output_dir / f"plate_{plate_count}.jpg"
        cv2.imwrite(str(output_path), plate_image)

        print(f"Plate {plate_count} saved: {output_path}")
        print(f"Confidence: {float(box.conf[0]):.4f}")
        print(f"Crop dimensions: {plate_image.shape}")
        print("------------------------")

print(f"\nTotal plates cropped: {plate_count}")
