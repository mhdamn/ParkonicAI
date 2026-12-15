from ultralytics import YOLO

# Load UAE license plate detection model
model = YOLO("models/plate_detection/uae_plate_yolov8n.pt")

# Test image
image_path = "dataset/uae_samples/uae_car_01.jpg"

# Detect license plates
results = model.predict(
    source=image_path,
    conf=0.25,
    save=True,
    show=False
)

# Display detection results
for result in results:
    print("\nDetection results:")

    if result.boxes is None or len(result.boxes) == 0:
        print("No license plates detected.")
        continue

    for box in result.boxes:
        confidence = float(box.conf[0])
        coordinates = box.xyxy[0].tolist()

        print("Class:", model.names[int(box.cls[0])])
        print("Confidence:", round(confidence, 4))
        print("Coordinates:", coordinates)

print("\nUAE plate detection test completed!")