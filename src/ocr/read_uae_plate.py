
import cv2
import easyocr

from pathlib import Path

# Initialize EasyOCR
# English model, running on CPU
reader = easyocr.Reader(['en'], gpu=False)

# Folder containing cropped plates
input_dir = Path("dataset/uae_samples/cropped")

# Process each cropped plate
for image_path in sorted(input_dir.glob("plate_*.jpg")):

    print(f"\nProcessing: {image_path.name}")

    # Read image
    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read image.")
        continue

    # Enlarge the plate image for OCR
    enlarged = cv2.resize(
        image,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )

    # Extract text
    results = reader.readtext(
        enlarged,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    )

    if not results:
        print("No text detected.")
        continue

    for bbox, text, confidence in results:
        print("Recognized text:", text)
        print("OCR confidence:", round(confidence, 4))

print("\nUAE plate OCR completed!")
