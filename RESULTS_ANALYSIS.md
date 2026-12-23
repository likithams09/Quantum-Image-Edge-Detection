# Quantum Image Edge Detection
## Results Analysis

### 1. Project Overview
This project implements and compares quantum-based image edge detection with classical edge detection techniques.

The project evaluates:
- Sobel Edge Detection
- Canny Edge Detection
- Laplacian Edge Detection
- Quantum Edge Detection

### 2. Visual Results
The project generates visual comparisons containing:
- Original input image
- Classical Sobel edge detection
- Classical Canny edge detection
- Classical Laplacian edge detection
- Quantum edge detection

Comparison images are available in:
results/graphs/

Individual prediction images are available in:
results/predictions/

### 3. Evaluation Metrics

The following results were obtained from the evaluation script.

| Algorithm | Accuracy | Precision | Recall | F1 Score | IoU |
|---|---:|---:|---:|---:|---:|
| Sobel | 0.8863 | 0.0264 | 0.3203 | 0.0488 | 0.0250 |
| Canny | 0.8828 | 0.0198 | 0.2456 | 0.0367 | 0.0187 |
| Laplacian | 0.8903 | 0.0187 | 0.2142 | 0.0343 | 0.0175 |
| Quantum | 0.7957 | 0.0179 | 0.3972 | 0.0342 | 0.0174 |

### 4. Results Interpretation

- Laplacian achieved the highest accuracy among the evaluated methods.
- Sobel achieved the highest F1 score and IoU.
- Quantum edge detection achieved the highest recall.
- Quantum detection identified a larger proportion of actual edge pixels but also requires further improvement in precision.
- Accuracy alone is not sufficient to judge edge detection performance because edge pixels generally represent a small portion of an image.

### 5. Key Observations

1. Classical algorithms provide different edge-detection characteristics.
2. Quantum edge detection successfully generated edge visualizations.
3. Quantum detection showed comparatively high recall.
4. Precision and IoU indicate that further optimization is required.
5. The results demonstrate a comparison of classical and quantum-inspired computational approaches, not proof of quantum advantage.

### 6. Limitations

- The current implementation uses quantum simulation rather than real quantum hardware.
- Results depend on image preprocessing and parameter selection.
- Evaluation quality depends on the availability and quality of ground-truth edge labels.
- The quantum approach requires further optimization and testing across more images.

### 7. Future Enhancements

- Test on a larger and more diverse image dataset.
- Improve quantum circuit design.
- Optimize quantum circuit parameters.
- Improve precision and IoU.
- Compare simulation results with real quantum hardware where available.

### 8. Conclusion

The project successfully implemented and evaluated classical and quantum edge-detection approaches.

The evaluation showed that classical Sobel achieved the strongest F1 score and IoU among the tested methods, while the quantum method achieved the highest recall.

The project provides a practical demonstration of applying quantum computing concepts to image processing and highlights areas for future improvement.
