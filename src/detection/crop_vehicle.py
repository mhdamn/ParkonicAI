
import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo11n.pt")

# Read original image
image_path = "dataset/samples/bus.jpg"
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

# Run detection
results = model.predict(
    source=image,
    conf=0.25,
    verbose=False
)

# Extract bus detection
for result in results:
    for box in result.boxes:

        class_id = int(box.cls[0])
        class_name = model.names[class_id]

        if class_name == "bus":

            # Get bounding-box coordinates
            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            # Crop detected bus
            cropped_image = image[y1:y2, x1:x2]

            # Save cropped image
            cv2.imwrite(
                "dataset/samples/cropped_bus.jpg",
                cropped_image
            )

            print("Bus cropped successfully!")
            print("Coordinates:", x1, y1, x2, y2)
            print("Crop dimensions:", cropped_image.shape)

            break

print("Cropping process completed!")
