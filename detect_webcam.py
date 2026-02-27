import cv2
from ultralytics import YOLO
import argparse
import os

def main():
    parser = argparse.ArgumentParser(description="YOLOv8 Webcam/Network Camera Object Detection")
    parser.add_argument("--source", type=str, default="http://root:root@192.168.1.90/axis-cgi/mjpg/video.cgi?camera=1",
                        help="Video source: 0 for local webcam or URL for IP camera")
    parser.add_argument("--output", type=str, default="Videos/output.mp4",
                        help="Path to save output video (optional)")
    parser.add_argument("--model", type=str, default="Models/yolov8n-seg.pt",
                        help="YOLOv8 model file")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold")
    parser.add_argument("--save", action="store_true", help="Save output video")
    args = parser.parse_args()

    # Load YOLOv8 model
    model = YOLO(args.model)
    model.info()

    # Determine video source
    try:
        source = int(args.source)  # Try to convert to int (for local webcam)
    except ValueError:
        source = args.source  # If fails, assume it's a URL

    # Open video capture
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open video source {args.source}.")
        return

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps != fps:  # Handle cameras that don't report FPS
        fps = 30

    # Video writer (only if --save is used)
    out = None
    if args.save:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break

        # Run YOLOv8 inference
        results = model(frame, conf=args.conf, verbose=False)

        # Draw results on frame
        annotated_frame = results[0].plot()

        # Show frame
        cv2.imshow("YOLOv8 Detection", annotated_frame)

        # Save frame if enabled
        if out is not None:
            out.write(annotated_frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()