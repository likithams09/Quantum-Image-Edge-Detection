import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.io import loadmat
from PIL import Image


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT / "data" / "raw" / "BSDS500"
    / "BSDS500" / "data"
)

IMAGE_ROOT = DATASET_ROOT / "images"
ANNOTATION_ROOT = DATASET_ROOT / "groundTruth"

PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

SPLITS = ["train", "val", "test"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# =====================================================
# 2. CREATE OUTPUT DIRECTORIES
# =====================================================

for split in SPLITS:

    (PROCESSED_ROOT / split / "rgb").mkdir(
        parents=True, exist_ok=True
    )

    (PROCESSED_ROOT / split / "grayscale").mkdir(
        parents=True, exist_ok=True
    )

    (PROCESSED_ROOT / split / "normalized").mkdir(
        parents=True, exist_ok=True
    )

    (PROCESSED_ROOT / split / "denoised").mkdir(
        parents=True, exist_ok=True
    )

    (PROCESSED_ROOT / split / "ground_truth").mkdir(
        parents=True, exist_ok=True
    )


# =====================================================
# 3. EXTRACT GROUND-TRUTH BOUNDARIES
# =====================================================

def extract_consensus_boundary(mat_path):

    mat_data = loadmat(mat_path)

    if "groundTruth" not in mat_data:
        raise ValueError("groundTruth field missing")

    ground_truth = mat_data["groundTruth"]

    boundary_maps = []

    # Each image can have multiple human annotations.
    for annotation in ground_truth.flat:

        boundaries = annotation["Boundaries"]

        for boundary in boundaries.flat:

            boundary_map = np.asarray(
                boundary, dtype=np.float32
            )

            boundary_maps.append(boundary_map)

    if not boundary_maps:
        raise ValueError("No boundary annotations found")

    stacked = np.stack(boundary_maps, axis=0)

    # Average the human annotations.
    consensus = np.mean(stacked, axis=0)

    # Binary boundary reference.
    binary = (consensus >= 0.5).astype(np.uint8)

    return consensus, binary, len(boundary_maps)


# =====================================================
# 4. IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image_path):

    with Image.open(image_path) as image:

        rgb = np.asarray(image.convert("RGB"))

    # RGB to grayscale.
    grayscale = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2GRAY
    )

    # Normalisation to range 0-1.
    normalized = grayscale.astype(
        np.float32
    ) / 255.0

    # Gaussian noise reduction.
    denoised = cv2.GaussianBlur(
        grayscale,
        (3, 3),
        sigmaX=0
    )

    return rgb, grayscale, normalized, denoised


# =====================================================
# 5. PROCESS COMPLETE DATASET
# =====================================================

def process_dataset():

    print("\n====================================")
    print("BSDS500 IMAGE PREPROCESSING")
    print("====================================")

    records = []

    for split in SPLITS:

        image_folder = IMAGE_ROOT / split
        annotation_folder = ANNOTATION_ROOT / split

        images = sorted(
            path for path in image_folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        print(f"\nProcessing {split.upper()}")

        for index, image_path in enumerate(images, 1):

            annotation_path = (
                annotation_folder / f"{image_path.stem}.mat"
            )

            if not annotation_path.exists():

                print(
                    f"Missing annotation: {image_path.name}"
                )

                continue

            try:

                rgb, grayscale, normalized, denoised = (
                    preprocess_image(image_path)
                )

                consensus, binary, annotation_count = (
                    extract_consensus_boundary(annotation_path)
                )

                if grayscale.shape != consensus.shape:

                    raise ValueError(
                        f"Image/annotation dimensions differ: "
                        f"{grayscale.shape} vs {consensus.shape}"
                    )

                filename = image_path.stem

                # Save RGB.
                Image.fromarray(rgb).save(
                    PROCESSED_ROOT / split / "rgb"
                    / f"{filename}.png"
                )

                # Save grayscale.
                cv2.imwrite(
                    str(
                        PROCESSED_ROOT / split / "grayscale"
                        / f"{filename}.png"
                    ),
                    grayscale
                )

                # Save normalized image.
                np.save(
                    PROCESSED_ROOT / split / "normalized"
                    / f"{filename}.npy",
                    normalized
                )

                # Save denoised image.
                cv2.imwrite(
                    str(
                        PROCESSED_ROOT / split / "denoised"
                        / f"{filename}.png"
                    ),
                    denoised
                )

                # Save soft consensus boundary.
                np.save(
                    PROCESSED_ROOT / split / "ground_truth"
                    / f"{filename}_consensus.npy",
                    consensus
                )

                # Save binary boundary.
                cv2.imwrite(
                    str(
                        PROCESSED_ROOT / split / "ground_truth"
                        / f"{filename}_binary.png"
                    ),
                    binary * 255
                )

                records.append({

                    "split": split,
                    "filename": image_path.name,
                    "width": grayscale.shape[1],
                    "height": grayscale.shape[0],
                    "annotation_count": annotation_count,
                    "edge_pixel_percentage": round(
                        float(binary.mean() * 100), 3
                    ),
                    "status": "success"

                })

                if index % 25 == 0:

                    print(
                        f"Processed {index}/{len(images)} images"
                    )

            except Exception as error:

                print(
                    f"ERROR processing {image_path.name}: {error}"
                )

                records.append({

                    "split": split,
                    "filename": image_path.name,
                    "status": "failed",
                    "error": str(error)

                })

    # Save preprocessing report.
    report = pd.DataFrame(records)

    report_path = (
        PROJECT_ROOT / "results" / "metrics"
        / "preprocessing_report.csv"
    )

    report_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    report.to_csv(report_path, index=False)

    print("\n====================================")
    print("PREPROCESSING SUMMARY")
    print("====================================")

    print(report["status"].value_counts())

    print(f"\nTotal processed records: {len(report)}")

    print(f"Report saved: {report_path}")

    print("\nPREPROCESSING COMPLETED")


# =====================================================
# 6. MAIN
# =====================================================

if __name__ == "__main__":

    process_dataset()