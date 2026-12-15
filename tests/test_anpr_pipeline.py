
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, Mock

import numpy as np

from src.anpr_pipeline import ANPRPipeline


class TestANPRPipeline(unittest.TestCase):

    @patch("src.anpr_pipeline.PlateValidator")
    @patch("src.anpr_pipeline.PlateRecognizer")
    @patch("src.anpr_pipeline.PlateProcessor")
    @patch("src.anpr_pipeline.PlateDetector")
    def test_pipeline_processes_and_saves_results(
        self,
        mock_detector_class,
        mock_processor_class,
        mock_recognizer_class,
        mock_validator_class
    ):

        # Arrange: configure mocked components

        detector = mock_detector_class.return_value

        detector.detect.return_value = [
            {
                "coordinates": [10, 20, 60, 70],
                "confidence": 0.90
            }
        ]

        processor = mock_processor_class.return_value
        processor.crop.return_value = np.zeros(
            (50, 50, 3),
            dtype=np.uint8
        )

        recognizer = mock_recognizer_class.return_value

        recognizer.recognize.return_value = [
            {
                "text": "58322",
                "confidence": 0.98
            }
        ]

        validator = mock_validator_class.return_value

        validator.validate.return_value = {
            "plate_text": "58322",
            "ocr_confidence": 0.98,
            "has_recognized_text": True,
            "review_required": False
        }

        # Act: run pipeline using a temporary directory

        with TemporaryDirectory() as temp_dir:

            temp_path = Path(temp_dir)

            image_path = temp_path / "vehicle.jpg"

            # Create a synthetic image
            import cv2

            cv2.imwrite(
                str(image_path),
                np.zeros((100, 100, 3), dtype=np.uint8)
            )

            pipeline = ANPRPipeline()

            results = pipeline.process(
                image_path=image_path,
                output_dir=temp_path / "output"
            )

            # Assert: verify pipeline result

            self.assertEqual(len(results), 1)

            self.assertEqual(
                results[0]["plate_text"],
                "58322"
            )

            self.assertFalse(
                results[0]["review_required"]
            )

            self.assertEqual(
                results[0]["review_reasons"],
                []
            )

            # Verify JSON file was generated

            json_path = (
                temp_path / "output" / "anpr_results.json"
            )

            self.assertTrue(json_path.exists())

            with open(json_path, encoding="utf-8") as file:
                saved_results = json.load(file)

            self.assertEqual(
                saved_results[0]["plate_text"],
                "58322"
            )


if __name__ == "__main__":
    unittest.main()
