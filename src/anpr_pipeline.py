
import json
from pathlib import Path

import cv2

from src.detection.plate_detector import PlateDetector
from src.processing.plate_processor import PlateProcessor
from src.ocr.plate_recognizer import PlateRecognizer
from src.validation.plate_validator import PlateValidator


class ANPRPipeline:

    def __init__(
        self,
        detection_confidence=0.25,
        review_detection_threshold=0.50,
        use_preprocessing=False
    ):
        # Initialize each component once
        self.detector = PlateDetector(
            confidence=detection_confidence
        )

        self.processor = PlateProcessor()
        self.recognizer = PlateRecognizer()
        self.validator = PlateValidator()

        self.review_detection_threshold = review_detection_threshold
        self.use_preprocessing = use_preprocessing

        self.project_root = Path(__file__).resolve().parent.parent

    def process(
        self,
        image_path,
        output_dir="dataset/uae_samples/anpr_output"
    ):

        image_path = Path(image_path)

        if not image_path.is_absolute():
            image_path = self.project_root / image_path

        # Load original vehicle image
        image = cv2.imread(str(image_path))

        if image is None:
            raise FileNotFoundError(
                f"Could not load image: {image_path}"
            )

        output_path = Path(output_dir)

        if not output_path.is_absolute():
            output_path = self.project_root / output_path

        output_path.mkdir(parents=True, exist_ok=True)

        # Detect number plates
        detections = self.detector.detect(image)

        pipeline_results = []

        for index, detection in enumerate(detections, start=1):

            coordinates = detection["coordinates"]
            detection_confidence = detection["confidence"]

            # Crop detected plate
            plate_crop = self.processor.crop(
                image,
                coordinates
            )

            crop_path = output_path / f"plate_{index}.jpg"

            try:
                relative_crop_path = crop_path.relative_to(
                    self.project_root
                )
            except ValueError:
                relative_crop_path = crop_path

            cv2.imwrite(str(crop_path), plate_crop)

            # Optional image preprocessing
            ocr_image = plate_crop

            if self.use_preprocessing:
                ocr_image = self.processor.preprocess(
                    plate_crop
                )

            # Recognize plate characters
            ocr_results = self.recognizer.recognize(
                ocr_image
            )

            # Normalize and assess OCR results
            validation = self.validator.validate(
                ocr_results
            )

            # Identify reasons for manual review
            review_reasons = []

            if detection_confidence < self.review_detection_threshold:
                review_reasons.append("LOW_DETECTION_CONFIDENCE")

            if validation["review_required"]:
                review_reasons.append("LOW_OCR_CONFIDENCE")

            if not validation["has_recognized_text"]:
                review_reasons.append("NO_RECOGNIZED_TEXT")

            review_required = len(review_reasons) > 0

            pipeline_results.append({
                "plate_id": index,
                "detection_confidence": round(
                    detection_confidence, 4
                ),
                "coordinates": coordinates,
                "crop_path": str(relative_crop_path),
                "ocr_results": ocr_results,
                "plate_text": validation["plate_text"],
                "ocr_confidence": validation["ocr_confidence"],
                "review_required": review_required,
                "review_reasons": review_reasons
            })

        # Save structured output
        json_path = output_path / "anpr_results.json"

        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(
                pipeline_results,
                file,
                indent=4,
                ensure_ascii=False
            )

        return pipeline_results
