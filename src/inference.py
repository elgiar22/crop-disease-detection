import argparse
import os
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from src.utils import extract_features, classify_severity, draw_results, parse_disease_name

def process_image(model, image_path, conf=0.5):
    image = Image.open(image_path)
    image_np = np.array(image)
    
    # Handle Grayscale or RGBA images
    if len(image_np.shape) == 2:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)
    elif image_np.shape[-1] == 4:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2RGB)
    
    # YOLOv8 expects BGR format when passed a numpy array
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    results = model(image_bgr, conf=conf)
    
    count, ratio = extract_features(results, image_np.shape)
    severity = classify_severity(ratio, count)
    
    output_img = draw_results(image_np, results, count, ratio, severity)
    
    # Convert RGB to BGR for OpenCV display
    output_img_bgr = cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR)
    
    print("\n===== Analysis =====")
    print(f"Image: {image_path}")
    print(f"Detected Objects: {count}")
    print(f"Infection Area: {ratio:.2f}%")
    print(f"Severity: {severity}")
    
    return output_img_bgr

def run_inference(source, weights_path, conf):
    if not os.path.exists(weights_path):
        print(f"Error: Model weights not found at {weights_path}")
        return
        
    model = YOLO(weights_path)
    
    if os.path.isdir(source):
        for filename in os.listdir(source):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(source, filename)
                out_img = process_image(model, img_path, conf)
                cv2.imshow("Result", out_img)
                key = cv2.waitKey(0)
                if key == ord('q') or key == 27: # press 'q' or 'Esc' to quit
                    break
    elif os.path.isfile(source):
        out_img = process_image(model, source, conf)
        cv2.imshow("Result", out_img)
        cv2.waitKey(0)
    else:
        print(f"Error: Source {source} not found.")

    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run YOLOv8 Inference")
    parser.add_argument("--source", type=str, required=True, help="Path to image or directory")
    parser.add_argument("--weights", type=str, required=True, help="Path to best.pt weights")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    
    args = parser.parse_args()
    run_inference(args.source, args.weights, args.conf)
