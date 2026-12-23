# Quantum Image Edge Detection. 

An interactive image-processing application that explores classical and quantum-inspired edge detection techniques using Python, Qiskit, and Streamlit.

## Project Overview

This project investigates how quantum computing concepts can be applied to image processing, particularly edge detection. It provides an interactive workbench to upload images, process them, visualize detected edges, and compare classical and quantum-based approaches.

## Features

- Upload images for processing.
- Image preprocessing and enhancement.
- Classical edge detection.
- Quantum edge detection using Qiskit.
- Classical versus quantum result comparison.
- Image visualization and evaluation.
- Graphical analysis of experimental results.
- Interactive Streamlit dashboard.

## Technologies Used

- Python
- Qiskit
- Streamlit
- NumPy
- Pandas
- Matplotlib
- Pillow
- OpenCV (if used in the implementation)

## Project Structure

```text
Quantum_Image_Edge_Detection/
│
├── app.py
├── dashboard_check.py
├── dataset_exploration.py
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── classical/
│   ├── quantum/
│   └── evaluation/
│
├── results/
│   ├── graphs/
│   ├── metrics/
│   └── predictions/
│
├── tests/
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/likithams09/Quantum-Image-Edge-Detection.git
```

Navigate into the project:

```bash
cd Quantum-Image-Edge-Detection
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

Start the Streamlit dashboard:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Methodology

1. Upload an input image.
2. Preprocess the image for analysis.
3. Apply classical edge detection.
4. Execute the quantum edge detection implementation.
5. Visualize the resulting edge maps.
6. Compare the experimental outputs.
7. Analyse the evaluation results.

## Results

The project generates visual comparisons and evaluation graphs to study the outputs of classical and quantum edge detection methods.

Results are available in the `results/` directory.

## Quantum Computing Concepts

The project explores quantum computing concepts through Qiskit-based circuit implementation and simulation.

The quantum implementation is evaluated experimentally using a simulator. This project does not claim a quantum advantage over classical image-processing methods.

## Limitations

- Quantum simulation performance depends on circuit size and available computing resources.
- Image dimensions may need to be reduced for quantum processing.
- Simulator results do not establish an advantage on real quantum hardware.
- Results depend on the implemented quantum algorithm and experimental configuration.

## Future Scope

- Test on real quantum hardware.
- Explore improved quantum image representations.
- Evaluate additional quantum edge detection algorithms.
- Improve performance and scalability.
- Expand the image dataset and evaluation metrics.

## Author

**Likitha M S**

## Acknowledgement

Developed as an individual Quantum Computing project. External libraries and frameworks are acknowledged in the implementation.
