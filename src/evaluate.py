import argparse
import os
from ultralytics import YOLO
from src.config import DATASET_DIR

def evaluate(weights_path, data_yaml):
    if not os.path.exists(weights_path):
        print(f"Error: Model weights not found at {weights_path}")
        return

    print(f"Loading model: {weights_path}")
    model = YOLO(weights_path)

    print("Running evaluation...")
    metrics = model.val(data=data_yaml)

    precision = metrics.box.mp   # mean precision
    recall = metrics.box.mr      # mean recall

    if (precision + recall) == 0:
        f1 = 0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)

    results = {
        "mAP50": metrics.box.map50,
        "mAP50-95": metrics.box.map,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
    }

    print("\n--- Evaluation Results ---")
    for k, v in results.items():
        print(f"{k:12s}: {v:.4f}")

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 Model")
    parser.add_argument("--weights", type=str, required=True, help="Path to best.pt weights")
    parser.add_argument("--data", type=str, default=os.path.join(DATASET_DIR, "data.yaml"), help="Path to data.yaml")
    
    args = parser.parse_args()
    evaluate(args.weights, args.data)
