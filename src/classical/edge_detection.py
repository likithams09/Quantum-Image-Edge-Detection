import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
import csv


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

RESULT_DIR = PROJECT_ROOT / "results" / "predictions"
GRAPH_DIR = PROJECT_ROOT / "results" / "graphs"
METRIC_DIR = PROJECT_ROOT / "results" / "metrics"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. DATASET IMAGE SELECTION
# ==========================================================

SPLIT = "train"

RGB_FOLDER = DATA_DIR / SPLIT / "rgb"

print("\n========================================")
print("CLASSICAL EDGE DETECTION")
print("========================================")

print("Dataset folder:", RGB_FOLDER)

if not RGB_FOLDER.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {RGB_FOLDER}"
    )

images = sorted(RGB_FOLDER.glob("*.png"))

if len(images) == 0:
    raise FileNotFoundError(
        "No PNG images found in the dataset."
    )

IMAGE_PATH = images[0]

print("Total available images:", len(images))
print("Selected image:", IMAGE_PATH.name)


# ==========================================================
# 3. LOAD IMAGE
# ==========================================================

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise ValueError("Unable to load selected image.")

gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

print("Image loaded successfully.")
print("Image dimensions:", gray.shape)


# ==========================================================
# 4. SOBEL EDGE DETECTION
# ==========================================================

sobel_x = cv2.Sobel(
    gray,
    cv2.CV_64F,
    1,
    0,
    ksize=3
)

sobel_y = cv2.Sobel(
    gray,
    cv2.CV_64F,
    0,
    1,
    ksize=3
)

sobel_magnitude = np.sqrt(
    sobel_x ** 2 + sobel_y ** 2
)

sobel_edges = cv2.convertScaleAbs(
    sobel_magnitude
)

print("Sobel detection completed.")


# ==========================================================
# 5. CANNY EDGE DETECTION
# ==========================================================

canny_edges = cv2.Canny(
    gray,
    threshold1=100,
    threshold2=200
)

print("Canny detection completed.")


# ==========================================================
# 6. LAPLACIAN EDGE DETECTION
# ==========================================================

laplacian = cv2.Laplacian(
    gray,
    cv2.CV_64F,
    ksize=3
)

laplacian_edges = cv2.convertScaleAbs(
    laplacian
)

print("Laplacian detection completed.")


# ==========================================================
# 7. SAVE INDIVIDUAL RESULTS
# ==========================================================

image_name = IMAGE_PATH.stem

cv2.imwrite(
    str(RESULT_DIR / f"{image_name}_sobel.png"),
    sobel_edges
)

cv2.imwrite(
    str(RESULT_DIR / f"{image_name}_canny.png"),
    canny_edges
)

cv2.imwrite(
    str(RESULT_DIR / f"{image_name}_laplacian.png"),
    laplacian_edges
)

print("Individual edge images saved.")


# ==========================================================
# 8. VISUAL COMPARISON
# ==========================================================

plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(sobel_edges, cmap="gray")
plt.title("Sobel Edge Detection")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(canny_edges, cmap="gray")
plt.title("Canny Edge Detection")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(laplacian_edges, cmap="gray")
plt.title("Laplacian Edge Detection")
plt.axis("off")

plt.tight_layout()

comparison_path = GRAPH_DIR / "classical_edge_comparison.png"

plt.savefig(
    comparison_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Comparison visualization saved.")


# ==========================================================
# 9. EDGE STATISTICS
# ==========================================================

def calculate_edge_statistics(edge_image):

    total_pixels = edge_image.size

    edge_pixels = np.count_nonzero(edge_image)

    edge_percentage = (
        edge_pixels / total_pixels
    ) * 100

    return edge_pixels, edge_percentage


methods = {
    "Sobel": sobel_edges,
    "Canny": canny_edges,
    "Laplacian": laplacian_edges
}


# ==========================================================
# 10. GENERATE METRICS REPORT
# ==========================================================

report_path = METRIC_DIR / "classical_edge_metrics.csv"

with open(
    report_path,
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Image",
        "Method",
        "Edge Pixels",
        "Edge Percentage"
    ])

    for method_name, edge_image in methods.items():

        edge_pixels, edge_percentage = (
            calculate_edge_statistics(edge_image)
        )

        writer.writerow([
            IMAGE_PATH.name,
            method_name,
            edge_pixels,
            round(edge_percentage, 4)
        ])

        print(
            f"{method_name}: "
            f"{edge_pixels} edge pixels "
            f"({edge_percentage:.2f}%)"
        )


# ==========================================================
# 11. COMPLETION
# ==========================================================

print("\n========================================")
print("CLASSICAL EDGE DETECTION COMPLETED")
print("========================================")

print("Selected image:", IMAGE_PATH.name)

print("Individual outputs:", RESULT_DIR)

print("Comparison graph:", comparison_path)

print("Metrics report:", report_path)

print("\nAll three algorithms executed successfully.")