import argparse
import os
from ultralytics import YOLO
from src.config import DATASET_DIR, RUNS_DIR

def train(epochs, imgsz, batch, augment, name, data_yaml, weights, device):
    print(f"Starting training: {name}")
    print(f"Epochs: {epochs}, Img Size: {imgsz}, Augment: {augment}, Device: {device}")
    
    if not os.path.exists(data_yaml):
        print(f"Error: data.yaml not found at {data_yaml}.")
        print("Please run `python -m src.download` first to download the dataset.")
        return

    if weights and os.path.exists(weights):
        print(f"Resuming from: {weights}")
        model = YOLO(weights)
    else:
        model = YOLO("yolov8n.pt")
    
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        augment=augment,
        name=name,
        device=device,
        batch=batch,
        workers=0,
        patience=20,
        deterministic=True,
        project=RUNS_DIR,
        exist_ok=True
    )
    print(f"Training completed. Results saved in {os.path.join(RUNS_DIR, name)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv8 Model")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size for training")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--augment", action="store_true", help="Enable data augmentation")
    parser.add_argument("--name", type=str, default="train_base", help="Experiment name")
    parser.add_argument("--data", type=str, default=os.path.join(DATASET_DIR, "data.yaml"), help="Path to data.yaml")
    parser.add_argument("--weights", type=str, default=None, help="Path to weights for resume training (e.g. runs/train_base/weights/last.pt)")
    parser.add_argument("--device", type=str, default="0", help="Device to train on: 'cpu', '0' for GPU 0, '0,1' for multi-GPU")
    
    args = parser.parse_args()
    
    train(
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        augment=args.augment,
        name=args.name,
        data_yaml=args.data,
        weights=args.weights,
        device=args.device
    )

