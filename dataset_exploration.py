import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image
from scipy.io import loadmat


# =====================================================
# 1. PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT / "data" / "raw" / "BSDS500" / "BSDS500" / "data"
)

IMAGE_ROOT = DATASET_ROOT / "images"
ANNOTATION_ROOT = DATASET_ROOT / "groundTruth"

RESULT_ROOT = PROJECT_ROOT / "results"

GRAPH_DIR = RESULT_ROOT / "graphs"
METRIC_DIR = RESULT_ROOT / "metrics"

GRAPH_DIR.mkdir(parents=True, exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. DATASET CONFIGURATION
# =====================================================

SPLITS = ["train", "val", "test"]

VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# =====================================================
# 3. DATASET EXPLORATION
# =====================================================

def explore_dataset():

    print("\n======================================")
    print("BSDS500 DATASET EXPLORATION")
    print("======================================")

    if not IMAGE_ROOT.exists():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_ROOT}")

    if not ANNOTATION_ROOT.exists():
        raise FileNotFoundError(
            f"Annotation directory not found: {ANNOTATION_ROOT}"
        )

    image_records = []
    split_summary = []

    total_images = 0
    total_annotations = 0

    for split in SPLITS:

        image_folder = IMAGE_ROOT / split
        annotation_folder = ANNOTATION_ROOT / split

        if not image_folder.exists():
            print(f"WARNING: Missing image folder: {image_folder}")
            continue

        if not annotation_folder.exists():
            print(f"WARNING: Missing annotation folder: {annotation_folder}")
            continue

        images = sorted(
            file for file in image_folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in VALID_IMAGE_EXTENSIONS
        )

        annotations = sorted(annotation_folder.glob("*.mat"))

        image_stems = {file.stem for file in images}
        annotation_stems = {file.stem for file in annotations}

        total_images += len(images)
        total_annotations += len(annotations)

        print(f"\nSplit: {split.upper()}")
        print(f"Images: {len(images)}")
        print(f"Annotations: {len(annotations)}")

        missing_annotations = image_stems - annotation_stems
        missing_images = annotation_stems - image_stems

        for image_path in images:

            try:

                with Image.open(image_path) as img:

                    width, height = img.size
                    image_format = img.format
                    mode = img.mode
                    file_size_kb = image_path.stat().st_size / 1024

                    img.verify()

                image_records.append({
                    "split": split,
                    "filename": image_path.name,
                    "width": width,
                    "height": height,
                    "channels_mode": mode,
                    "format": image_format,
                    "file_size_kb": round(file_size_kb, 2),
                    "has_annotation": image_path.stem in annotation_stems,
                    "is_corrupted": False
                })

            except Exception as error:

                image_records.append({
                    "split": split,
                    "filename": image_path.name,
                    "width": None,
                    "height": None,
                    "channels_mode": None,
                    "format": None,
                    "file_size_kb": None,
                    "has_annotation": image_path.stem in annotation_stems,
                    "is_corrupted": True
                })

                print(f"Corrupted image: {image_path.name} - {error}")

        split_summary.append({
            "split": split,
            "image_count": len(images),
            "annotation_count": len(annotations),
            "missing_annotations": len(missing_annotations),
            "missing_images": len(missing_images)
        })

        if missing_annotations:
            print("Images without annotations:", sorted(missing_annotations))

        if missing_images:
            print("Annotations without images:", sorted(missing_images))

    # =================================================
    # 4. SAVE DATASET REPORTS
    # =================================================

    image_df = pd.DataFrame(image_records)
    summary_df = pd.DataFrame(split_summary)

    image_df.to_csv(
        METRIC_DIR / "image_inventory.csv",
        index=False
    )

    summary_df.to_csv(
        METRIC_DIR / "dataset_summary.csv",
        index=False
    )

    # =================================================
    # 5. PRINT SUMMARY
    # =================================================

    print("\n======================================")
    print("FINAL DATASET SUMMARY")
    print("======================================")

    print(f"Total images: {total_images}")
    print(f"Total annotations: {total_annotations}")

    if not image_df.empty:

        valid_images = image_df[~image_df["is_corrupted"]]

        print(f"Valid images: {len(valid_images)}")
        print(f"Corrupted images: {image_df['is_corrupted'].sum()}")

        print("\nImage dimensions:")
        print(
            valid_images[["width", "height"]]
            .describe()
            .round(2)
        )

        print("\nImage formats:")
        print(valid_images["format"].value_counts())

    print("\nSplit summary:")
    print(summary_df.to_string(index=False))

    return image_df, summary_df


# =====================================================
# 6. DATASET VISUALISATION
# =====================================================

def generate_visualisations(image_df, summary_df):

    if image_df.empty:
        print("No images available for visualisation.")
        return

    valid_images = image_df[~image_df["is_corrupted"]]

    sns.set_theme(style="whitegrid")

    # Image distribution

    plt.figure(figsize=(8, 5))

    sns.barplot(
        data=summary_df,
        x="split",
        y="image_count"
    )

    plt.title("BSDS500 Image Distribution")
    plt.xlabel("Dataset Split")
    plt.ylabel("Number of Images")

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "image_distribution.png",
        dpi=300
    )

    plt.close()

    # Image dimensions

    plt.figure(figsize=(8, 5))

    sns.scatterplot(
        data=valid_images,
        x="width",
        y="height",
        hue="split"
    )

    plt.title("Image Width vs Height")
    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "image_dimensions.png",
        dpi=300
    )

    plt.close()

    # Image file size

    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=valid_images,
        x="split",
        y="file_size_kb"
    )

    plt.title("Image File Size Distribution")
    plt.ylabel("File Size (KB)")

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "image_file_sizes.png",
        dpi=300
    )

    plt.close()

    print("\nVisualisations saved successfully.")


# =====================================================
# 7. GROUND-TRUTH ANNOTATION INSPECTION
# =====================================================

def inspect_annotations():

    print("\n======================================")
    print("GROUND-TRUTH ANNOTATION INSPECTION")
    print("======================================")

    annotation_files = list(ANNOTATION_ROOT.rglob("*.mat"))

    if not annotation_files:
        print("No MAT annotation files found.")
        return

    sample_file = annotation_files[0]

    print("Sample annotation:", sample_file.name)

    mat_data = loadmat(sample_file)

    print("MAT file keys:")

    for key in mat_data.keys():

        if not key.startswith("__"):
            print("-", key)

    print("\nAnnotation file successfully loaded.")


# =====================================================
# 8. MAIN EXECUTION
# =====================================================

if __name__ == "__main__":

    image_df, summary_df = explore_dataset()

    generate_visualisations(image_df, summary_df)

    inspect_annotations()

    print("\n======================================")
    print("DATASET EXPLORATION COMPLETED")
    print("======================================")

    print(f"Reports saved in: {METRIC_DIR}")
    print(f"Graphs saved in: {GRAPH_DIR}")