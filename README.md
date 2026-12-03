# Handwritten Digit Recognition with Adaptive Preprocessing

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-Web%20App-teal)

A computer vision project that recognizes handwritten digits with a compact convolutional neural network (CNN). The repository includes a FastAPI web application, MNIST training and inference code, and a reproducible robustness study comparing training-free preprocessing pipelines for shifted, transparent, noisy, blurred, and corrupted images.

The live demo is available at: <https://handwritten-digit-recognition-4uqp.onrender.com/>

## Research Publication

**Adaptive Geometry-Aware Preprocessing for Robust Handwritten Digit Recognition**

- Authors: Sharad Rathore and Rohit Prajapati
- Supervisor: Dr. H. N. Verma
- Institution: ITM University, Gwalior, Madhya Pradesh, India
- Publication: [Zenodo record 24780318](https://zenodo.org/records/24780318)
- DOI/record: <https://doi.org/10.5281/zenodo.24780318>

The Zenodo record includes the published paper PDF and describes the adaptive preprocessing method, experimental protocol, results, and conclusions.

**Suggested citation**

```text
Rathore, S., & Prajapati, R. (2026).
Adaptive Geometry-Aware Preprocessing for Robust Handwritten Digit Recognition.
Zenodo. https://doi.org/10.5281/zenodo.24780318
```

## Key Results

The research keeps the trained CNN fixed and evaluates four preprocessing pipelines on the complete 10,000-image MNIST test set across 23 corruption conditions.

| Pipeline | Clean accuracy | Mean accuracy | Worst accuracy |
|---|---:|---:|---:|
| Raw resize | 99.12% | 70.59% | 2.94% |
| Conventional crop-and-center | 95.18% | 87.37% | 11.35% |
| Otsu preprocessing | 95.12% | 90.44% | 63.30% |
| Adaptive geometry-aware | **98.81%** | **94.00%** | **73.71%** |

Notable results for the adaptive pipeline:

- 98.81% clean accuracy
- 98.81% accuracy for transparent RGBA inputs
- 95.34% accuracy for 0.6× scaled digits
- 77.87% accuracy under severe combined corruption

## Features

- Compact TensorFlow/Keras CNN trained on MNIST
- FastAPI `/predict` endpoint for image uploads
- Responsive browser interface for drawing workflow and image uploads
- Alpha-channel flattening and background-polarity handling
- Conditional crop-and-scale geometry normalization
- 23-condition corruption suite
- Accuracy, macro-F1, per-class, and robustness reports
- Reproducible preprocessing variants and experiment scripts

## Adaptive Preprocessing

The proposed pipeline, `v8_adaptive`, performs the following steps:

1. Flatten alpha onto a contrasting background.
2. Convert the image to grayscale.
3. Estimate background polarity from the median of the border pixels.
4. Invert the image when needed so that ink is represented as bright pixels.
5. Create an ink mask using a fixed threshold of 20.
6. Apply crop-and-scale normalization only if:
   - the input is not 28×28,
   - the ink bounding-box center differs by more than 3 pixels from the image center, or
   - the longest bounding-box side is outside 14–22 pixels.
7. Fit the longest side to 20 pixels, center it on a 28×28 canvas, and normalize to `[0, 1]`.

This conditional approach preserves clean and already well-positioned digits instead of resizing every input aggressively.

## Requirements

- Python 3.11 recommended
- TensorFlow or TensorFlow CPU
- FastAPI and Uvicorn
- Pillow and NumPy
- Optional development dependencies: pytest, scikit-learn, SciPy, Matplotlib

## Installation

```bash
git clone https://github.com/sharaddh/digit-recognition-CV.git
cd digit-recognition-CV
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux/macOS**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

## Run the Web Application

The repository includes a trained model at `artifacts/digit_cnn.keras`, so the app can be started without retraining.

```bash
python app.py
```

Open <http://localhost:8000>.

The same server can also be started with Uvicorn:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

## Train the Model

Training downloads MNIST through TensorFlow/Keras and saves the best model to `artifacts/digit_cnn.keras`.

```bash
python -m src.train
```

Options:

```bash
python -m src.train --epochs 15 --batch-size 128
```

Default training settings:

- 28×28×1 grayscale input
- 32-filter first convolution
- 64-filter second convolution
- 128-unit dense layer
- 0.5 dropout
- Adam optimizer
- 128 batch size
- 15 epochs
- 10% validation split
- random seed 42

## API

### `GET /`

Returns the web application.

### `POST /predict`

Accepts an image file as multipart form data.

Example:

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@path/to/digit.png"
```

Example response:

```json
{
  "digit": 7,
  "confidence": 0.998
}
```

The endpoint returns `400` for invalid image files and `422` when no digit can be detected.

## Run Tests

```bash
pytest -q
```

## Run Robustness Experiments

Use the experiment suite to generate predictions and robustness reports:

```bash
python -m experiments.run_robustness --suite main --output-dir paper/results_full
python -m experiments.run_robustness --suite ablation --output-dir paper/results_ablation
python -m experiments.run_robustness --suite all --limit 100 --output-dir paper/results_quick
```

The scripts support output-directory and suite selection arguments; run the module help for the available options:

```bash
python -m experiments.run_robustness --help
```

Experiment outputs include:

- `summary.csv`
- `robustness.csv`
- `per_class.csv`
- `table_main.csv` and `table_main.md`
- `table_ablation.csv` and `table_ablation.md`
- Prediction arrays in `predictions/`
- Figures in `figures/`

The repository also stores generated research outputs under `paper/results_full/`, `paper/results_quick/`, and related directories.

## Deployment

The included `render.yaml` is configured for deployment on Render:

- Runtime: Python
- Build: `pip install -r requirements.txt`
- Start: `uvicorn app:app --host 0.0.0.0 --port $PORT --workers 1`
- Health check: `/`

## Related Links

- [Live demonstration](https://handwritten-digit-recognition-4uqp.onrender.com/)
- [Zenodo research record](https://zenodo.org/records/24780318)
- [Source repository](https://github.com/sharaddh/digit-recognition-CV)

## License

Add an appropriate open-source license for the repository and its published software before redistribution under a license that grants reuse rights.
