
import cv2
import numpy as np

# Original vehicle image
image_path = "dataset/uae_samples/uae_car_01.jpg"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(image_path)

# Resize for easier display if image is large
display_scale = min(1.0, 1200 / image.shape[1])

display_image = cv2.resize(
    image,
    None,
    fx=display_scale,
    fy=display_scale
)

points = []

def select_corner(event, x, y, flags, param):

    if event == cv2.EVENT_LBUTTONDOWN:

        # Convert display coordinates to original coordinates
        original_x = int(x / display_scale)
        original_y = int(y / display_scale)

        points.append([original_x, original_y])

        print(f"Point {len(points)}: ({original_x}, {original_y})")

        cv2.circle(
            display_image,
            (x, y),
            6,
            (0, 255, 0),
            -1
        )

        cv2.imshow("Select Plate Corners", display_image)


cv2.namedWindow("Select Plate Corners")
cv2.setMouseCallback("Select Plate Corners", select_corner)

print("Select four plate corners in this order:")
print("1. Top-left")
print("2. Top-right")
print("3. Bottom-right")
print("4. Bottom-left")
print("Press ESC to cancel.")

cv2.imshow("Select Plate Corners", display_image)

while True:

    key = cv2.waitKey(1) & 0xFF

    if len(points) == 4 or key == 27:
        break

cv2.destroyAllWindows()

if len(points) != 4:
    print("Selection cancelled.")
    raise SystemExit

# Source coordinates
source_points = np.float32(points)

# Destination rectangle
width = 400
height = 150

destination_points = np.float32([
    [0, 0],
    [width - 1, 0],
    [width - 1, height - 1],
    [0, height - 1]
])

# Calculate transformation
matrix = cv2.getPerspectiveTransform(
    source_points,
    destination_points
)

# Apply perspective correction
corrected = cv2.warpPerspective(
    image,
    matrix,
    (width, height)
)

# Save result
output_path = "dataset/uae_samples/cropped/plate_1_perspective_corrected.jpg"

cv2.imwrite(output_path, corrected)

print("\nPerspective correction completed!")
print("Saved:", output_path)
print("Output dimensions:", corrected.shape)
