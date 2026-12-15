
import easyocr


class PlateRecognizer:

    def __init__(self, languages=None, gpu=False):

        if languages is None:
            languages = ['en']

        # Load OCR model once
        self.reader = easyocr.Reader(
            languages,
            gpu=gpu
        )

    def recognize(self, image):

        results = self.reader.readtext(
            image,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )

        recognized_text = []

        for bbox, text, confidence in results:

            recognized_text.append({
                "text": text,
                "confidence": float(confidence)
            })

        return recognized_text
