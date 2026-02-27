import argparse
import os
from ultralytics import YOLO

def train_model(model_name, data_yaml, epochs, imgsz, batch):
    # 1. Sanity Check: Ensure the YAML file exists
    if not os.path.exists(data_yaml):
        print(f"Error: YAML file not found at {data_yaml}")
        return

    # 2. Load the model
    # We use the argument passed by the user
    print(f"--- Loading model: {model_name} ---")
    model = YOLO(model_name)

    # 3. Start Training
    print(f"--- Starting training on {data_yaml} ---")
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=0,      # Use 'cpu' if you don't have an NVIDIA GPU
        save=True,
        plots=True
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv8-seg on Farm Dataset")
    
    # Arguments
    parser.add_argument("--model", type=str, default="Models/yolov8n.pt", 
                        help="Model variant: yolov8n-seg.pt, yolov8s-seg.pt, etc.")
    parser.add_argument("--yaml", type=str, default="Dataset/data.yaml", 
                        help="Path to your data.yaml file")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16, 
                        help="Reduce this if you get 'Out of Memory' errors")

    args = parser.parse_args()

    train_model(
        model_name=args.model,
        data_yaml=args.yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch
    )