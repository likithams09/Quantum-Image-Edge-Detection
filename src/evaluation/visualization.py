from pathlib import Path
import cv2
import matplotlib.pyplot as plt

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data" / "processed"

# Select dataset split
SPLIT = "train"

# Image folder
RGB_FOLDER = DATA / SPLIT / "rgb"

print("Checking image folder:", RGB_FOLDER)
print("Folder exists:", RGB_FOLDER.exists())

# Find available images
if not RGB_FOLDER.exists():
    raise FileNotFoundError(
        f"RGB folder not found: {RGB_FOLDER}"
    )

available_images = sorted(RGB_FOLDER.glob("*.png"))

print("Total available images:", len(available_images))

if len(available_images) == 0:
    raise FileNotFoundError(
        "No PNG images found in the RGB folder."
    )

# Select the first available image
IMAGE_PATH = available_images[0]

print("Selected image:", IMAGE_PATH.name)

# Load image
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise ValueError(
        f"OpenCV could not load the image: {IMAGE_PATH}"
    )

# Convert BGR to RGB
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Display image
plt.figure(figsize=(8, 6))
plt.imshow(image_rgb)
plt.title(f"Selected Image: {IMAGE_PATH.name}")
plt.axis("off")
plt.show()

print("IMAGE LOADED SUCCESSFULLY")