
from src.anpr_pipeline import ANPRPipeline


# Create pipeline
pipeline = ANPRPipeline()

# Process vehicle image
results = pipeline.process(
    "dataset/uae_samples/uae_car_01.jpg"
)

# Display results
for plate in results:

    print("\n-----------------------------")
    print("Plate ID:", plate["plate_id"])
    print("Detected Text:", plate["plate_text"])
    print("Detection Confidence:", plate["detection_confidence"])
    print("OCR Confidence:", plate["ocr_confidence"])
    print("Manual Review Required:", plate["review_required"])

print("\nANPR processing completed.")
