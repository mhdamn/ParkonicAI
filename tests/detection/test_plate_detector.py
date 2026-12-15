
from shapely.geometry import box
import torch
import unittest
from unittest.mock import Mock

from src.detection.plate_detector import PlateDetector


class TestPlateDetector(unittest.TestCase):

    def setUp(self):

        self.detector = PlateDetector.__new__(PlateDetector)

        self.detector.model = Mock()
        self.detector.confidence = 0.25

    def test_detect_returns_plate_coordinates(self):

        box = Mock()
        box.xyxy = torch.tensor([[10, 20, 100, 80]])
        box.conf = torch.tensor([0.95])

        result = Mock()
        result.boxes = [box]

        self.detector.model.predict.return_value = [result]

        detections = self.detector.detect("sample_image")

        self.assertEqual(len(detections), 1)
        self.assertEqual(
            detections[0]["coordinates"],
            [10, 20, 100, 80]
        )
        self.assertAlmostEqual(
            detections[0]["confidence"],
            0.95,
            places=5
        )

    def test_detect_returns_empty_when_no_plates_found(self):

        result = Mock()
        result.boxes = None

        self.detector.model.predict.return_value = [result]

        detections = self.detector.detect("sample_image")

        self.assertEqual(detections, [])

    def test_detect_handles_multiple_plates(self):

        box1 = Mock()
        box1.xyxy = torch.tensor([[10, 20, 100, 80]])
        box1.conf = torch.tensor([0.95])

        box2 = Mock()
        box2.xyxy = torch.tensor([[120, 30, 200, 90]])
        box2.conf = torch.tensor([0.85])

        result = Mock()
        result.boxes = [box1, box2]

        self.detector.model.predict.return_value = [result]

        detections = self.detector.detect("sample_image")

        self.assertEqual(len(detections), 2)


if __name__ == "__main__":
    unittest.main()
