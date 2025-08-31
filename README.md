# YOLO-Based Face Dataset Creator

This Python script captures face images from your webcam and creates a dataset formatted for YOLO training.

## Features
- Real-time face detection using `face_recognition`
- Saves images and corresponding YOLO-format text files
- Normalizes face coordinates
- Supports configurable class IDs for real or fake faces
- Customizable padding, save interval, and dataset path

## Requirements
- Python 3.8+
- OpenCV (`pip install opencv-python`)
- face_recognition (`pip install face_recognition`)

## Usage
1. Set your dataset path:
```python
DS_PATH = r'path/to/your/dataset'
