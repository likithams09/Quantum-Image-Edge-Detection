import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
IMAGE_DIR = DATA_DIR / "train" / "rgb"

RESULT_DIR = ROOT / "results" / "predictions" / "quantum"
GRAPH_DIR = ROOT / "results" / "graphs"
METRIC_DIR = ROOT / "results" / "metrics"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
GRAPH_DIR.mkdir(parents=True, exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. SELECT IMAGE
# ============================================================

print("\nQUANTUM EDGE DETECTION")

print("Checking image folder:", IMAGE_DIR)

if not IMAGE_DIR.exists():
    raise FileNotFoundError(
        f"Image folder not found: {IMAGE_DIR}"
    )

images = sorted(IMAGE_DIR.glob("*.png"))

if not images:
    raise FileNotFoundError(
        "No PNG images found in the training RGB folder."
    )

IMAGE_PATH = images[0]

print("Total images available:", len(images))
print("Selected image:", IMAGE_PATH.name)


# ============================================================
# 3. LOAD AND PREPROCESS IMAGE
# ============================================================

image = cv2.imread(str(IMAGE_PATH))

if image is None:
    raise ValueError("Unable to load selected image.")

original = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Resize to reduce quantum simulation time
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

gray = cv2.resize(
    gray,
    (32, 32),
    interpolation=cv2.INTER_AREA
)

print("Image loaded successfully.")
print("Quantum processing dimensions:", gray.shape)


# ============================================================
# 4. CLASSICAL GRADIENT CALCULATION
# ============================================================

gray_float = gray.astype(np.float32) / 255.0

gradient_x = cv2.Sobel(
    gray_float,
    cv2.CV_32F,
    1,
    0,
    ksize=3
)

gradient_y = cv2.Sobel(
    gray_float,
    cv2.CV_32F,
    0,
    1,
    ksize=3
)

gradient_magnitude = np.sqrt(
    gradient_x ** 2 + gradient_y ** 2
)

# Normalize gradient values
gradient_magnitude = gradient_magnitude / (
    np.max(gradient_magnitude) + 1e-8
)


# ============================================================
# 5. QUANTUM CIRCUIT
# ============================================================

backend = AerSimulator()

SHOTS = 128

quantum_circuits = []

print("\nCreating quantum circuits...")

for row in range(32):

    for col in range(32):

        edge_strength = float(
            gradient_magnitude[row, col]
        )

        # Encode edge strength as a quantum phase
        theta = np.pi * edge_strength

        circuit = QuantumCircuit(1, 1)

        circuit.h(0)

        circuit.rz(theta, 0)

        circuit.h(0)

        circuit.measure(0, 0)

        quantum_circuits.append(circuit)

print("Total quantum circuits created:", len(quantum_circuits))


# ============================================================
# 6. RUN QUANTUM SIMULATION
# ============================================================

print("\nRunning quantum simulation...")

job = backend.run(
    quantum_circuits,
    shots=SHOTS
)

result = job.result()

quantum_edge_map = np.zeros((32, 32), dtype=np.float32)

index = 0

for row in range(32):

    for col in range(32):

        counts = result.get_counts(index)

        probability_one = (
            counts.get("1", 0) / SHOTS
        )

        quantum_edge_map[row, col] = probability_one

        index += 1

print("Quantum simulation completed.")


# ============================================================
# 7. GENERATE QUANTUM EDGE IMAGE
# ============================================================

quantum_edge_uint8 = (
    quantum_edge_map * 255
).astype(np.uint8)

_, quantum_binary = cv2.threshold(
    quantum_edge_uint8,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

print("Quantum edge map generated.")


# ============================================================
# 8. SAVE RESULTS
# ============================================================

quantum_path = (
    RESULT_DIR / f"{IMAGE_PATH.stem}_quantum.png"
)

binary_path = (
    RESULT_DIR / f"{IMAGE_PATH.stem}_quantum_binary.png"
)

cv2.imwrite(
    str(quantum_path),
    quantum_edge_uint8
)

cv2.imwrite(
    str(binary_path),
    quantum_binary
)

print("Quantum edge image saved:", quantum_path)
print("Binary edge image saved:", binary_path)


# ============================================================
# 9. CLASSICAL COMPARISON
# ============================================================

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

sobel = cv2.magnitude(
    sobel_x,
    sobel_y
)

sobel = cv2.normalize(
    sobel,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)

canny = cv2.Canny(
    gray,
    50,
    150
)


# ============================================================
# 10. VISUALIZATION
# ============================================================

plt.figure(figsize=(12, 9))

plt.subplot(2, 2, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original Grayscale Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(sobel, cmap="gray")
plt.title("Classical Sobel Edge Detection")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(canny, cmap="gray")
plt.title("Classical Canny Edge Detection")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(quantum_edge_uint8, cmap="gray")
plt.title("Quantum Edge Detection")
plt.axis("off")

plt.tight_layout()

comparison_path = (
    GRAPH_DIR / "quantum_edge_comparison.png"
)

plt.savefig(
    comparison_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nComparison graph saved:", comparison_path)


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n======================================")
print("QUANTUM EDGE DETECTION COMPLETED")
print("======================================")

print("Selected image:", IMAGE_PATH.name)
print("Quantum circuits executed:", len(quantum_circuits))
print("Measurement shots per circuit:", SHOTS)
print("Quantum output:", quantum_path)
print("Binary output:", binary_path)
print("Comparison graph:", comparison_path)

print("\nAll quantum edge detection operations completed successfully.")