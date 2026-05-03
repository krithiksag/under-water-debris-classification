# Underwater Debris Classification and Risk Analysis

## Overview
Underwater debris poses a serious threat to marine ecosystems and autonomous underwater vehicles (AUVs). This project presents a deep learning-based system to detect, segment, and analyze underwater debris using computer vision techniques.

The system not only detects debris but also evaluates its navigation risk and environmental impact, providing a comprehensive solution for marine monitoring.

---

## Features
- Debris detection and segmentation using YOLOv8m-seg  
- Image enhancement using Gray World White Balance (GWB) and Underwater Contrast Modification (UCM)  
- Dual risk scoring system:
  - Navigation risk based on size, position, and hardness  
  - Environmental risk based on material type and persistence  
- Deep learning pipeline with optimized training and augmentation  
- Pixel-level segmentation masks along with bounding boxes  

---

## System Architecture
The system follows a multi-stage pipeline:

1. Input Image  
2. Preprocessing (GWB + UCM)  
3. YOLOv8 Segmentation  
4. Feature Extraction (size, position)  
5. Risk Scoring (Navigation and Environmental)  
6. Visualization and Output  

---

## Dataset
- TrashCan Instance Dataset  
- Over 7000 underwater images  
- 22 object classes (filtered for debris detection)  
- Includes pixel-level segmentation masks  

---

## Tech Stack
- Languages: Python  
- Libraries: OpenCV, NumPy, Pandas  
- Frameworks: YOLOv8, PyTorch  
- Tools: Jupyter Notebook, Streamlit  

---

## Model Details
- Model: YOLOv8m-seg (Instance Segmentation)  
- Optimizer: AdamW  
- Techniques:
  - Data augmentation (mosaic, scaling, flipping)  
  - Learning rate scheduling  
  - Mixed precision training  

---

## Evaluation Metrics
- Precision  
- Recall  
- mAP@50  
- mAP@50-95  

---

## Risk Scoring Mechanism

### Navigation Risk
Calculated using:
- Object size  
- Position (distance from center)  
- Material hardness  

### Environmental Risk
Calculated using:
- Material hazard level  
- Object size  

---

## Sample Output
- Bounding boxes for detected debris  
- Pixel-level segmentation masks  
- Risk scores for each object  
![Sample Output](assets/sample.png)
---

