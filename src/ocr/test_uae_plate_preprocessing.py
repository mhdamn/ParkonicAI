
import cv2
import easyocr
from pathlib import Path

reader = easyocr.Reader(['en'], gpu=False)

input_dir = Path("dataset/uae_samples/cropped")

for image_path in sorted(input_dir.glob("plate_*.jpg")):

    print(f"\nProcessing: {image_path.name}")

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    # Enlarge image
    enlarged = cv2.resize(
        image,
        None,
        fx=4,
        fy=4,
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

    # Save processed image
    output_path = input_dir / f"{image_path.stem}_enhanced.jpg"
    cv2.imwrite(str(output_path), enhanced)

    # Run OCR
    results = reader.readtext(
        enhanced,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    )

    if not results:
        print("No text detected.")
        continue

    for bbox, text, confidence in results:
        print(
            f"Text: {text} | "
            f"Confidence: {confidence:.4f}"
        )

print("\nPreprocessing test completed!")
