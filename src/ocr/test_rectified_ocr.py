
import cv2
import easyocr

# Initialize OCR
reader = easyocr.Reader(['en'], gpu=False)

# Read transformed plate
image_path = "dataset/uae_samples/cropped/plate_1_rectified.jpg"
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(image_path)

# Run OCR
results = reader.readtext(
    image,
    allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
)

print("\nOCR Results:")

for bbox, text, confidence in results:
    print("Text:", text)
    print("Confidence:", round(confidence, 4))

print("\nRectified OCR test completed!")
