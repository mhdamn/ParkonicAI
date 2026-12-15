
import re


class PlateValidator:

    def normalize(self, ocr_results):

        # Keep results with reasonable OCR confidence
        accepted = [
            item for item in ocr_results
            if item["confidence"] >= 0.50
        ]

        # Remove spaces and special characters
        normalized_parts = []

        for item in accepted:

            text = re.sub(
                r"[^A-Z0-9]",
                "",
                item["text"].upper()
            )

            if text:
                normalized_parts.append(text)

        return "".join(normalized_parts)

    def assess_confidence(self, ocr_results):

        if not ocr_results:
            return 0.0

        accepted = [
            item["confidence"]
            for item in ocr_results
        ]

        # Average OCR confidence of detected text regions
        return round(
            sum(accepted) / len(accepted),
            4
        )

    def validate(self, ocr_results):

        plate_text = self.normalize(ocr_results)

        confidence = self.assess_confidence(ocr_results)

        return {
            "plate_text": plate_text,
            "ocr_confidence": confidence,
            "has_recognized_text": bool(plate_text),
            "review_required": confidence < 0.50
        }
