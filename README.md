# ParkonicAI

**AI-powered Vehicle Detection and Automatic Number Plate Recognition (ANPR) research project**, focused on UAE vehicle registration plates and parking camera applications.

The project explores computer vision, deep learning, OCR, and AI model integration to build a modular ANPR solution that can eventually integrate with parking management systems and .NET applications.

## Project Objectives

- Vehicle detection using YOLO.
- UAE license plate detection.
- OCR-based number plate recognition.
- Image preprocessing and perspective correction experiments.
- Confidence-based recognition and validation.
- Manual review for uncertain recognition results.
- Vehicle tracking and parking camera integration.
- Python AI services with future .NET integration.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | AI development |
| PyTorch | Deep learning framework |
| Ultralytics YOLO | Object and license plate detection |
| OpenCV | Image processing |
| EasyOCR | Optical Character Recognition |
| NumPy | Image and numerical operations |
| unittest | Automated testing |
| Jupyter Notebook | AI experimentation |

## Architecture

The current implementation follows a modular pipeline:

```text
Vehicle Image
     |
     v
Plate Detection (YOLO)
     |
     v
Plate Cropping (OpenCV)
     |
     v
Image Preprocessing (Optional)
     |
     v
Text Recognition (EasyOCR)
     |
     v
Confidence Validation
     |
     v
ANPR Result + Manual Review Decision
     |
     v
JSON Output
```

## Project Structure

```text
ParkonicAI/
│
├── dataset/
│   ├── samples/
│   ├── uae_samples/
│   └── evaluation/
│       ├── images/
│       └── labels/
│
├── models/
│   └── plate_detection/
│
├── notebooks/
│
├── src/
│   ├── detection/
│   │   └── plate_detector.py
│   │
│   ├── ocr/
│   │   └── plate_recognizer.py
│   │
│   ├── processing/
│   │   └── plate_processor.py
│   │
│   ├── validation/
│   │   └── plate_validator.py
│   │
│   ├── tracking/
│   │
│   ├── anpr_pipeline.py
│   ├── test_pipeline.py
│   ├── visualize_anpr.py
│   └── check_environment.py
│
├── tests/
│   ├── detection/
│   ├── processing/
│   ├── validation/
│   └── test_anpr_pipeline.py
│
├── requirements.txt
└── README.md
```

## Implemented Features

### 1. License Plate Detection

- YOLO-based UAE license plate detection.
- Bounding box coordinates and detection confidence.
- Multiple plate detection within an image.

### 2. Image Processing

- Automatic license plate cropping.
- Image boundary handling.
- Image resizing and grayscale conversion.
- CLAHE-based contrast enhancement.
- Perspective correction experiments.

### 3. OCR Recognition

- EasyOCR-based text recognition.
- Alphanumeric character recognition.
- OCR confidence extraction.
- Configurable image preprocessing.

### 4. Plate Validation

- OCR text normalization.
- Low-confidence recognition filtering.
- Confidence assessment.
- Manual review decisions.

### 5. ANPR Pipeline

The modular pipeline combines detection, processing, OCR, and validation.

Results are exported to:

```text
dataset/uae_samples/anpr_output/
```

The pipeline generates:

- Cropped plate images.
- `anpr_results.json`
- Detection and OCR confidence values.
- Manual review indicators and reasons.

## Environment Setup

The project uses Python 3.12.

Create and activate a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Check the environment:

```bash
python src/check_environment.py
```

**Note:** The trained model weights and dataset images are maintained locally and are excluded from Git. Make sure the required model and sample image files are available before running the real-model pipeline.

## Running the ANPR Pipeline

Run the real-model pipeline:

```bash
python -m src.test_pipeline
```

This executes the YOLO detection and EasyOCR recognition workflow against the configured UAE vehicle sample.

## Automated Testing

The project includes automated tests for the individual components and pipeline orchestration.

Run all tests:

```bash
python -m unittest discover -s tests -v
```

Current test coverage:

| Component | Tests |
|---|---:|
| Plate Detection | 3 |
| Image Processing | 4 |
| Plate Validation | 4 |
| ANPR Pipeline | 1 |
| **Total** | **12** |

All 12 tests are currently passing.

The pipeline orchestration test uses mocked components to verify the workflow and JSON output independently of the actual AI models.

## Current Development Status

| Feature | Status |
|---|---|
| YOLO plate detection | Implemented |
| Plate cropping | Implemented |
| OCR recognition | Implemented |
| Image preprocessing | Experimental |
| Confidence validation | Implemented |
| Manual review decision | Implemented |
| JSON result generation | Implemented |
| Automated unit tests | 12 passing |
| UAE plate accuracy evaluation | Planned |
| Emirate-specific format validation | Planned |
| Vehicle tracking | Planned |
| Live camera / RTSP integration | Planned |
| Python API service | Planned |
| .NET application integration | Planned |

## Upcoming Milestones

1. Build an independent UAE vehicle evaluation dataset.
2. Measure detection and OCR accuracy.
3. Improve complete alphanumeric plate recognition.
4. Implement UAE emirate-specific plate format validation.
5. Explore vehicle tracking and video processing.
6. Integrate live parking camera streams.
7. Expose the AI pipeline through a Python API.
8. Integrate the AI service with .NET applications.

## Project Vision

The long-term goal is to develop a reliable and modular ANPR solution for parking management environments, combining computer vision, AI-based recognition, real-time camera processing, and enterprise application integration.
