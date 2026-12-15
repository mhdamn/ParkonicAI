
import unittest

import numpy as np

from src.processing.plate_processor import PlateProcessor


class TestPlateProcessor(unittest.TestCase):

    def setUp(self):
        self.processor = PlateProcessor()

        # Create a synthetic 100x100 color image
        self.image = np.zeros((100, 100, 3), dtype=np.uint8)

    def test_crop_returns_correct_dimensions(self):

        cropped = self.processor.crop(
            self.image,
            [10, 20, 60, 70]
        )

        self.assertEqual(cropped.shape, (50, 50, 3))

    def test_crop_handles_image_boundaries(self):

        cropped = self.processor.crop(
            self.image,
            [-10, -10, 50, 50]
        )

        self.assertEqual(cropped.shape, (50, 50, 3))

    def test_crop_rejects_invalid_coordinates(self):

        with self.assertRaises(ValueError):
            self.processor.crop(
                self.image,
                [150, 150, 200, 200]
            )

    def test_preprocessing_returns_grayscale_image(self):

        processed = self.processor.preprocess(
            self.image,
            scale=2
        )

        self.assertEqual(processed.shape, (200, 200))
        self.assertEqual(processed.ndim, 2)


if __name__ == "__main__":
    unittest.main()
