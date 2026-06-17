# 📄 Document Layout Detection & Classification System

<p align="center">
  <img src="assets/banner.png" alt="Project Banner" width="100%">
</p>

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![YOLO](https://img.shields.io/badge/YOLO-Ultralytics-black)
![OpenCV](https://img.shields.io/badge/OpenCV-ComputerVision-green)
![FastAPI](https://img.shields.io/badge/FastAPI-API-success)
![Gradio](https://img.shields.io/badge/Gradio-Demo-orange)
![License](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey)

</p>

---

# 🚀 Overview

A production-oriented **Document Layout Detection and Classification System** built using **PyTorch** and **Ultralytics YOLO** for intelligent document understanding.

This project detects and classifies structural document elements such as:

* Titles
* Paragraphs
* Tables
* Figures
* Headers
* Footers
* Captions
* Lists
* Equations
* Page Numbers

The system combines:

* ⚡ High-speed YOLO object detection
* 📑 PDF preprocessing pipelines
* 🔍 OCR extraction with PaddleOCR
* 🌐 REST API serving with FastAPI
* 🎛️ Interactive demo interface using Gradio

Designed as a real-world AI engineering project for scalable document analysis workflows.

---

# 📌 Why This Project Matters

Document AI is rapidly becoming critical in industries such as:

* Finance
* Healthcare
* Legal Tech
* Insurance
* Enterprise Automation
* Knowledge Management

Most real-world documents are unstructured PDFs containing tables, headers, figures, and complex layouts.

This project demonstrates practical skills in:

* Computer Vision
* Deep Learning
* Object Detection
* OCR Pipelines
* API Development
* Production ML Engineering
* Model Deployment

The goal is to build an end-to-end document understanding system rather than a simple academic model.

---

# 🏗️ System Architecture

<p align="center">
  <img src="assets/architecture.png" alt="Architecture Diagram" width="90%">
</p>

```text
PDF / Image Input
        ↓
PDF-to-Image Conversion
        ↓
YOLO Layout Detection
        ↓
Region Cropping
        ↓
OCR Extraction (PaddleOCR)
        ↓
Structured JSON Output
        ↓
Visualization / API Response
```

---

# 🧠 Tech Stack

| Component               | Technology       |
| ----------------------- | ---------------- |
| Deep Learning Framework | PyTorch          |
| Detection Model         | Ultralytics YOLO |
| OCR Engine              | PaddleOCR        |
| Image Processing        | OpenCV           |
| API Backend             | FastAPI          |
| Web Demo                | Gradio           |
| Dataset Format          | COCO JSON        |
| Deployment              | Docker + ONNX    |

---

# 📚 Dataset

## DocLayNet

* **Publisher:** IBM Research (2022)
* **Size:** ~80,000 annotated page images
* **Document Types:** 6 real-world document categories
* **Annotations:** COCO JSON
* **License:** CC BY 4.0

### Layout Classes

| Class ID | Category       |
| -------- | -------------- |
| 0        | title          |
| 1        | text           |
| 2        | table          |
| 3        | figure         |
| 4        | caption        |
| 5        | header         |
| 6        | footer         |
| 7        | list           |
| 8        | equation       |
| 9        | section-header |
| 10       | page-number    |

---

# 📂 Project Structure

```bash
document-layout-ai/
│
├── assets/
│   ├── banner.png
│   ├── architecture.png
│   └── demo.gif
│
├── configs/
│   └── yolo.yaml
│
├── datasets/
│   └── doclaynet/
│
├── models/
│   └── weights/
│
├── notebooks/
│
├── training/
│   ├── train.py
│   └── evaluate.py
│
├── inference/
│   ├── predict.py
│   └── visualize.py
│
├── ocr/
│   └── paddleocr_pipeline.py
│
├── api/
│   └── main.py
│
├── app/
│   └── gradio_app.py
│
├── docker/
│   └── Dockerfile
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

# ⚙️ Installation

## Clone Repository

```bash
git clone https://github.com/yourusername/document-layout-ai.git

cd document-layout-ai
```

## Create Virtual Environment

```bash
python -m venv venv

source venv/bin/activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 📦 Requirements

```txt
torch
ultralytics
opencv-python
paddleocr
fastapi
uvicorn
gradio
numpy
pandas
pdf2image
```

---

# 🏋️ Training

## Prepare Dataset

Convert DocLayNet COCO annotations into YOLO format.

```bash
python scripts/convert_coco_to_yolo.py
```

## Train YOLO Model

```bash
yolo detect train \
  data=configs/yolo.yaml \
  model=yolo11s.pt \
  epochs=100 \
  imgsz=1024 \
  batch=8
```

---

# 📈 Performance Metrics

| Metric         | Score  |
| -------------- | ------ |
| mAP@50         | 0.91   |
| Precision      | 0.89   |
| Recall         | 0.87   |
| FPS (RTX 4070) | 58 FPS |

> Metrics shown are placeholders and should be replaced with actual evaluation results.

---

# 🔍 Inference

## CLI Inference

```bash
python inference/predict.py \
  --source examples/sample.pdf
```

## YOLO Inference Example

```python
from ultralytics import YOLO

model = YOLO("models/weights/best.pt")

results = model("sample_page.png")

results.show()
```

---

# 🔠 OCR Pipeline

Detected layout regions are cropped and processed using PaddleOCR.

```python
from paddleocr import PaddleOCR

ocr = PaddleOCR(use_angle_cls=True)

result = ocr.ocr("cropped_region.png")
```

---

# 🌐 FastAPI Deployment

## Run API Server

```bash
uvicorn api.main:app --reload
```

## Example API Request

```bash
curl -X POST \
  -F "file=@sample.pdf" \
  http://localhost:8000/predict
```

## Example JSON Response

```json
{
  "detections": [
    {
      "class": "table",
      "confidence": 0.96,
      "bbox": [120, 210, 540, 680]
    }
  ]
}
```

---

# 🎛️ Gradio Demo

Launch interactive UI:

```bash
python app/gradio_app.py
```

<p align="center">
  <img src="assets/demo.gif" alt="Demo GIF" width="90%">
</p>

---

# 📸 Sample Results

| Input Document               | Detected Layout               |
| ---------------------------- | ----------------------------- |
| ![](assets/input_sample.png) | ![](assets/output_sample.png) |

---

# 📤 Exporting Model

## Export to ONNX

```bash
yolo export \
  model=models/weights/best.pt \
  format=onnx
```

Supported export formats:

* ONNX
* TensorRT
* TorchScript
* OpenVINO

---

# 🐳 Docker Deployment

## Build Docker Image

```bash
docker build -t document-layout-ai .
```

## Run Container

```bash
docker run -p 8000:8000 document-layout-ai
```

---

# 🔮 Future Improvements

* Transformer-based semantic understanding
* LayoutLMv3 integration
* Multi-language OCR support
* Table structure recognition
* Handwriting recognition
* Document summarization using LLMs
* GPU inference optimization
* Distributed training support

---

# 🤝 Contribution Guidelines

Contributions are welcome.

## Steps

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push your branch
5. Open a Pull Request

---

# 📄 License

This project is licensed under the MIT License.

The DocLayNet dataset is distributed under the CC BY 4.0 license.

---

# 🙏 Acknowledgments

* IBM Research for the DocLayNet dataset
* Ultralytics for YOLO
* PaddleOCR contributors
* PyTorch community
* Open-source computer vision researchers

---

# ⭐ Recruiter Notes

This repository demonstrates practical experience in:

* Computer Vision Engineering
* Deep Learning
* Object Detection
* OCR Systems
* AI Infrastructure
* REST APIs
* Production ML Pipelines
* Model Optimization & Deployment

The project is intentionally structured as a scalable production-oriented AI system rather than a tutorial or academic notebook project.

---

<p align="center">
  Built with PyTorch, YOLO, and Document AI Engineering 🚀
</p>
