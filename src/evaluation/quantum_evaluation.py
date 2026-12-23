import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    jaccard_score
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "train"
GROUND_TRUTH_DIR = DATA_DIR / "ground_truth"

PREDICTION_DIR = ROOT / "results" / "predictions"
QUANTUM_DIR = PREDICTION_DIR / "quantum"

METRIC_DIR = ROOT / "results" / "metrics"
METRIC_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. SELECT IMAGE
# ============================================================

IMAGE_NAME = "100075"

ground_truth_path = (
    GROUND_TRUTH_DIR / f"{IMAGE_NAME}_consensus.npy"
)

if not ground_truth_path.exists():
    raise FileNotFoundError(
        f"Ground truth not found: {ground_truth_path}"
    )

ground_truth = np.load(ground_truth_path)

print("\nGROUND TRUTH LOADED")
print("Shape:", ground_truth.shape)


# ============================================================
# 3. LOAD GROUND TRUTH
# ============================================================

if ground_truth.ndim == 3:
    ground_truth = ground_truth[:, :, 0]

ground_truth = ground_truth.astype(np.float32)

if ground_truth.max() > 1:
    ground_truth = ground_truth / 255.0

ground_truth = (
    ground_truth >= 0.5
).astype(np.uint8)


# ============================================================
# 4. LOAD PREDICTION IMAGES
# ============================================================

prediction_files = {
    "Sobel": PREDICTION_DIR / f"{IMAGE_NAME}_sobel.png",
    "Canny": PREDICTION_DIR / f"{IMAGE_NAME}_canny.png",
    "Laplacian": PREDICTION_DIR / f"{IMAGE_NAME}_laplacian.png",
    "Quantum": QUANTUM_DIR / f"{IMAGE_NAME}_quantum_binary.png"
}


# ============================================================
# 5. EVALUATION FUNCTION
# ============================================================

def evaluate_prediction(name, image_path):

    if not image_path.exists():
        print(f"Skipping {name}: file not found")
        print("Expected:", image_path)
        return None

    prediction = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if prediction is None:
        print(f"Skipping {name}: unable to read image")
        return None

    # Resize prediction to ground-truth dimensions
    prediction = cv2.resize(
        prediction,
        (ground_truth.shape[1], ground_truth.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    prediction = (
        prediction > 127
    ).astype(np.uint8)

    y_true = ground_truth.flatten()
    y_pred = prediction.flatten()

    metrics = {
        "Algorithm": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "IoU": jaccard_score(
            y_true, y_pred, zero_division=0
        )
    }

    return metrics


# ============================================================
# 6. RUN EVALUATION
# ============================================================

print("\n====================================")
print("QUANTUM VS CLASSICAL EVALUATION")
print("====================================")

results = []

for algorithm, path in prediction_files.items():

    print(f"\nEvaluating {algorithm}...")

    result = evaluate_prediction(
        algorithm,
        path
    )

    if result is not None:
        results.append(result)


# ============================================================
# 7. GENERATE REPORT
# ============================================================

if not results:
    raise RuntimeError(
        "No prediction files were available for evaluation."
    )

results_df = pd.DataFrame(results)

report_path = (
    METRIC_DIR / "quantum_classical_evaluation.csv"
)

results_df.to_csv(
    report_path,
    index=False
)

print("\nEVALUATION RESULTS")
print(results_df.to_string(index=False))

print("\nEvaluation report saved:")
print(report_path)

print("\nEVALUATION COMPLETED SUCCESSFULLY")