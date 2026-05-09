# YOLOv8 Crop Disease Detection

A modular project for training and running a YOLOv8 object-detection model on a crop disease dataset, with a Streamlit web UI for interactive inference.

## Project Structure

```
crop-disease-project/
├── app.py              # Streamlit web UI
├── src/
│   ├── config.py       # Paths & Roboflow settings
│   ├── download.py     # Dataset download from Roboflow
│   ├── train.py        # Training script (CLI)
│   ├── evaluate.py     # Evaluation script (CLI)
│   ├── inference.py    # CLI inference with OpenCV display
│   └── utils.py        # Feature extraction, severity, drawing
├── dataset/            # Downloaded dataset (gitignored)
├── runs/               # Training outputs (gitignored)
├── requirements.txt
└── .env                # ROBOFLOW_API_KEY (gitignored)
```

## Setup

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   # Windows: venv\Scripts\activate
   # Linux/Mac: source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Add your Roboflow API key to the `.env` file:
   ```text
   ROBOFLOW_API_KEY=your_api_key_here
   ```

## Usage

### 1. Download Dataset
```bash
python -m src.download
```

### 2. Train Model
```bash
# Baseline — short run, no augmentation
python -m src.train --epochs 10 --imgsz 320 --name train_base

# Full training with augmentation
python -m src.train --epochs 100 --imgsz 320 --augment --name Exp1

# Resume from a checkpoint
python -m src.train --weights runs/train_base/weights/last.pt --name train_base

# Fine-tune from a previous best
python -m src.train --weights runs/Exp1/weights/best.pt --epochs 30 --name Exp2
```

### 3. Evaluate Model
```bash
python -m src.evaluate --weights runs/Exp1/weights/best.pt
python -m src.evaluate --weights runs/train_base/weights/best.pt

```

### 4. Run Inference (CLI)
```bash
python -m src.inference --source test.jpg --weights runs/Exp1/weights/best.pt
```

### 5. Web UI (Streamlit)
```bash
streamlit run app.py
```
