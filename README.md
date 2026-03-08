# Weapon Detection System using YOLOv8

## Overview
This project implements a real-time weapon detection system using the YOLOv8 object detection model. The system detects weapons such as guns, knives, and heavy weapons from webcam video streams.

The model was fine-tuned using a custom dataset sourced from Roboflow and performs real-time inference using OpenCV.

---

## Tech Stack
- Python
- PyTorch
- YOLOv8 (Ultralytics)
- OpenCV

---

## Features
- Real-time webcam weapon detection
- Bounding box visualization
- Confidence-based filtering
- Image inference support

---

## Model
The project uses the **YOLOv8 Nano** architecture for fast real-time inference.

Training configuration:
- Epochs: 50
- Image size: 640
- GPU: NVIDIA RTX 4050
- mAP@50 ≈ 0.53

---

## Dataset
The dataset was created by merging multiple Roboflow datasets containing weapon images.

Classes used:
- Gun
- Knife
- Heavy Weapon

Dataset split:
- Training: 80%
- Validation: 20%

Due to repository size limitations, the dataset is not included in this repository.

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
│   ├── demo_webcam.png  
│   └── demo_terminal.png  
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

Example real-time weapon detection using webcam:

![Weapon Detection Demo](results/demo_webcam.png)

The model detects weapons such as guns and knives in real time and draws bounding boxes with confidence scores.

---

## Limitations
- Knife misclassification due to class imbalance
- Performance affected by lighting conditions
- Small objects are harder to detect
- False positives may occur due to dataset imbalance and limited negative samples.

---

## Future Improvements
- Increase dataset size
- Better data augmentation
- Deploy as a web application