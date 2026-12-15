
from ultralytics import YOLO


class PlateDetector:

    def __init__(
        self,
        model_path="models/plate_detection/uae_plate_yolov8n.pt",
        confidence=0.25
    ):
        self.model = YOLO(model_path)
        self.confidence = confidence

    def detect(self, image):

        results = self.model.predict(
            source=image,
            conf=self.confidence,
            verbose=False
        )

        detections = []

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                detections.append({
                    "coordinates": [x1, y1, x2, y2],
                    "confidence": float(box.conf[0])
                })

        return detections
