# Real-Time ASL Digit Recognition

A two-stage computer-vision pipeline that recognizes American Sign Language digits from images or a live webcam feed. **YOLOv8n** first localizes the hand, then a compact **PyTorch CNN** classifies the cropped region.

Team project for DATASCI 3000B (Western University, Winter 2026) by Josh Ray, Ashton Cross and Anthony Lam.

<!-- Screenshot suggestion: add docs/webcam_demo.png (live prediction overlay) and docs/confusion_matrix.png from test.py and uncomment:
![Webcam demo](docs/webcam_demo.png)
![Confusion matrix](docs/confusion_matrix.png)
-->

## Pipeline

```
Image / webcam frame
      │
      ▼
YOLOv8n hand detection ──► crop highest-confidence box
      │
      ▼
Grayscale · resize 128×128 · normalize (mean 0.5, std 0.5)
      │
      ▼
SimpleCNN (2 conv blocks → adaptive pool → FC) ──► predicted digit
```

## Results

Evaluated on the binary 0-vs-1 task presented in the final report:

| Metric | Value |
| --- | --- |
| Validation accuracy | 100% (50/50) |
| Validation loss | 1.6 × 10⁻⁴ |
| End-to-end latency | ~130 ms per frame on CPU (mostly YOLO) |

The validation set is small (50 images), so these numbers are optimistic. Training on all ten digit classes and fuller evaluation (confusion matrix, precision, recall and F1 via `test.py`) were added afterwards.

## Models compared

- `models/model_CNN.py`: **SimpleCNN**, the deployed model (16→32 channels, 128 hidden units)
- `models/complex_CNN.py`: **ASLNet**, a deeper CNN for comparison
- `models/SVM.py`: linear SVM implemented in PyTorch with a multi-class hinge loss
- `models/random_forest.py`: scikit-learn random-forest baseline

## Tech stack

Python · PyTorch · torchvision · Ultralytics YOLOv8 · OpenCV · scikit-learn · NumPy · Seaborn/Matplotlib

## Getting started

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

1. Download the [American Sign Language Digits Dataset](https://www.kaggle.com/) from Kaggle and arrange the images as `data/<digit>/*.jpg`.
2. Train: `python train.py` (Adam, lr 1e-3, batch 32, 10 epochs).
3. Evaluate: `python test.py` for the classification report and confusion matrix.
4. Live demo: `python Camera.py` (Linux) or `python Camera_windows.py` (Windows). Hold your hand in the centre box; press the exit key to close.

## Author

**Joshua Ray** · Mechatronic Systems Engineering & Computer Science, Western University · [joshray.ca](https://joshray.ca) · [LinkedIn](https://www.linkedin.com/in/josh-ray-999557232)
