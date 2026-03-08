# Weapon Detection System (YOLOv8)

## Overview

This project implements a **real-time weapon detection system** using the YOLOv8 object detection model and OpenCV.
The system detects weapons such as **guns, knives, and heavy weapons** from webcam video streams and highlights them with bounding boxes and confidence scores.

The model was **fine-tuned on a custom dataset sourced from Roboflow** and deployed for real-time inference.

---

## Tech Stack

* Python
* PyTorchs
* YOLOv8 (Ultralytics)
* OpenCV
* Roboflow Dataset

---

## Features

* Real-time weapon detection using webcam
* Bounding box visualization
* Confidence-based filtering to reduce false detections
* Weapon alert message when a weapon is detected
* FPS display for real-time performance monitoring

---

## Model Details

Model Architecture: **YOLOv8 Nano (YOLOv8n)**

Training configuration:

* Epochs: **50**
* Image Size: **640**
* Framework: **PyTorch**
* GPU: **NVIDIA RTX 4050**
* mAP@50: **~0.53**

The model was trained using **transfer learning from the YOLOv8 pre-trained weights**.

---

## Dataset

The dataset was created by merging multiple weapon detection datasets available on **Roboflow Universe**.

Classes used:

* Gun
* Knife
* Heavy Weapon

Dataset split:

* Training: **80%**
* Validation: **20%**

Images are annotated in **YOLO format** with bounding box labels.

Due to repository size limitations, the full dataset is not included in this repository.

---

## Project Structure

Weapon-Detection-System
│
├── dataset
│   └── dataset_info.md
│
├── model
│   └── best.pt
│
├── results
│   └── demo_webcam.png
│
├── src
│   ├── webcam.py
│   ├── predict.py
│   └── train.py
│
├── requirements.txt
└── README.md

---

## Results

Example real-time detection from webcam:

![Weapon Detection Demo](results/demo_webcam.png)

The system detects weapons in real-time and highlights them with bounding boxes and confidence scores.

---

## How to Run

Install dependencies:

pip install -r requirements.txt

Run webcam detection:

python src/webcam.py

Press **Q** to exit the webcam.

---

## Limitations

* Knife misclassification may occur due to dataset imbalance
* Performance may be affected by lighting conditions
* Small objects are harder to detect
* False positives may occur due to limited negative samples in the dataset

---

## Future Improvements

* Increase dataset size for better accuracy
* Add more negative samples (non-weapon objects)
* Improve data augmentation techniques
* Deploy as a web application or surveillance system
* Integrate automatic alert or logging system for detected weapons

---

## Author

**Santhiya**
B.E. Computer Science Engineering
Machine Learning & AI Enthusiast
