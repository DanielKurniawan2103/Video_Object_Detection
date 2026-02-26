import cv2
from ultralytics import YOLO
import argparse
import os

def main():
    parser = argparse.ArgumentParser(description="YOLOv8 Video Object Detection")
    parser.add_argument("--input", type=str, required=True, help="Path to input video")
    parser.add_argument("--output", type=str, default="Videos/output.mp4", help="Path to save output video")
    parser.add_argument("--model", type=str, default="Models/yolov8n-seg.onnx", help="YOLOv8 model file")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = parser.parse_args()

    # Load YOLOv8 model
    model = YOLO(args.model)
    #model.info()

    # Open video
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run YOLOv8 inference
        results = model(frame, conf=args.conf, verbose=False)

        # Draw results on frame
        annotated_frame = results[0].plot()

        # Show frame
        cv2.imshow("YOLOv8 Detection", annotated_frame)

        # Save frame
        out.write(annotated_frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()