
import unittest

from src.validation.plate_validator import PlateValidator


class TestPlateValidator(unittest.TestCase):

    def setUp(self):
        self.validator = PlateValidator()

    def test_accepts_high_confidence_text(self):

        ocr_results = [
            {"text": "58322", "confidence": 0.98}
        ]

        result = self.validator.validate(ocr_results)

        self.assertEqual(result["plate_text"], "58322")
        self.assertTrue(result["has_recognized_text"])

    def test_rejects_low_confidence_text(self):

        ocr_results = [
            {"text": "58322", "confidence": 0.25}
        ]

        result = self.validator.validate(ocr_results)

        self.assertEqual(result["plate_text"], "")
        self.assertFalse(result["has_recognized_text"])

    def test_normalizes_text(self):

        ocr_results = [
            {"text": " ab-123 ", "confidence": 0.95}
        ]

        result = self.validator.validate(ocr_results)

        self.assertEqual(result["plate_text"], "AB123")

    def test_empty_ocr_results(self):

        result = self.validator.validate([])

        self.assertEqual(result["plate_text"], "")
        self.assertEqual(result["ocr_confidence"], 0.0)
        self.assertTrue(result["review_required"])


if __name__ == "__main__":
    unittest.main()
