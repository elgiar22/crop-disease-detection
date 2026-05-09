import os
from roboflow import Roboflow
from src.config import ROBOFLOW_API_KEY, WORKSPACE_NAME, PROJECT_NAME, VERSION_NUMBER, DATASET_DIR
def download_dataset():
    if not ROBOFLOW_API_KEY:
        print("Error: ROBOFLOW_API_KEY not found in environment (.env file).")
        return

    print(f"Downloading dataset to {DATASET_DIR}...")

    try:
        rf = Roboflow(api_key=ROBOFLOW_API_KEY)
        project = rf.workspace(WORKSPACE_NAME).project(PROJECT_NAME)
        version = project.version(VERSION_NUMBER)

        # Download dataset into the configured directory
        dataset = version.download("yolov8", location=DATASET_DIR)
        print(f"Download complete. Dataset saved to: {DATASET_DIR}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("Please check your API key and network connection.")

if __name__ == "__main__":
    download_dataset()
