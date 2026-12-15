
import cv2


class PlateProcessor:

    def crop(self, image, coordinates):

        x1, y1, x2, y2 = coordinates

        height, width = image.shape[:2]

        # Keep coordinates within image boundaries
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(width, x2)
        y2 = min(height, y2)

        # Extract plate region
        cropped = image[y1:y2, x1:x2]

        if cropped.size == 0:
            raise ValueError("Invalid plate coordinates")

        return cropped

    def preprocess(self, image, scale=3):

        # Resize image
        enlarged = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC
        )

        # Convert to grayscale
        gray = cv2.cvtColor(
            enlarged,
            cv2.COLOR_BGR2GRAY
        )

        # Improve local contrast
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        enhanced = clahe.apply(gray)

        return enhanced
