# YOLOv8 Video Object Detection

This project runs YOLOv8 object detection on a video file and saves the annotated output.

## Features

- Loads any video file
- Runs YOLOv8 detection
- Displays results live
- Saves output video

---

## Requirements

- Python 3.8+
- pip

---

## Installation

1. Clone the repository:

   git clone <your-repo-url>
   cd yolov8-video-detection

2. Create a virtual environment (recommended):

   python -m venv venv
   source venv/bin/activate      # Linux / Mac
   venv\Scripts\activate         # Windows

3. Install dependencies:

   pip install -r requirements.txt

---

## Download YOLOv8 Model

By default, the script uses:

- yolov8n.pt (Nano model)

It will automatically download on first run.

You can also manually download models from:
https://docs.ultralytics.com/models/yolov8/

Available models:
- yolov8n.pt (fastest)
- yolov8s.pt
- yolov8m.pt
- yolov8l.pt
- yolov8x.pt (most accurate)

---

## Usage

Run detection on a video:

    python detect_video.py --input input.mp4

Specify output file:

    python detect_video.py --input input.mp4 --output result.mp4

Use a different model:

    python detect_video.py --input input.mp4 --model yolov8s.pt

Change confidence threshold:

    python detect_video.py --input input.mp4 --conf 0.4

---

## Controls

- Press `q` to stop processing.

---

## GPU Support (Optional)

If you have CUDA installed:

    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

YOLOv8 will automatically use GPU if available.

---

## Example

    python detect_video.py --input traffic.mp4 --model yolov8n.pt

---

## Conversion 

    yolo export model=Models/yolov8n-seg.pt format=onnx opset=12 simplify=False
    python -m onnxslim Models/yolov8n-seg.onnx Models/yolov8n-seg-slim.onnx