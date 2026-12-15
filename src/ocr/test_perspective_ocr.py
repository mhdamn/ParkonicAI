
import cv2
import easyocr

# Initialize OCR
reader = easyocr.Reader(['en'], gpu=False)

image_path = (
    "dataset/uae_samples/cropped/"
    "plate_1_perspective_corrected.jpg"
)

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(image_path)

# Convert to grayscale
gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

# Run OCR
results = reader.readtext(
    gray,
    allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
)

print("\nPerspective-corrected OCR results:")

for bbox, text, confidence in results:
    print("Text:", text)
    print("Confidence:", round(confidence, 4))

print("\nPerspective OCR test completed!")
