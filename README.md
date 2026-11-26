# Crop Disease Detection with YOLOv8

Train and evaluate a YOLOv8 object detector on a crop disease dataset, then run image inference from the command line or a Streamlit app.

## Setup

```bash
git clone https://github.com/elgiar22/crop-disease-detection.git
cd crop-disease-detection
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

## Dataset

Create a local `.env` file and set `ROBOFLOW_API_KEY` to a key with access to the Roboflow dataset configured in [src/config.py](src/config.py). From the repository root, download its YOLOv8 export.

```bash
python -m src.download
```

The training and evaluation scripts expect `dataset/data.yaml` by default. If you already have a YOLO-format dataset, pass its configuration with `--data /path/to/data.yaml`. Check that the configuration points to the intended image splits and class names.

## Training

```bash
# Short baseline
python -m src.train --epochs 10 --imgsz 320 --name train_base

# Longer experiment with the augmentation flag
python -m src.train --epochs 100 --imgsz 320 --augment --name Exp1
```

Training defaults to GPU index 0. Add `--device cpu` for a CPU run and adjust `--batch` to fit available memory. Runs are written under `runs/`. Use distinct run names to keep artifacts separate. A successful run normally produces `weights/best.pt` and `weights/last.pt` inside its run directory.

Pass `--weights` to initialize a new run from an existing checkpoint. This starts a new training run with the supplied model weights. Optimizer state and epoch counters are not resumed by this command.

```bash
python -m src.train --weights runs/Exp1/weights/best.pt --epochs 30 --name Exp2
```

## Evaluation

```bash
python -m src.evaluate --weights runs/Exp1/weights/best.pt --data dataset/data.yaml
```

The evaluator uses the validation split by default and prints mAP at IoU 0.50, mAP averaged across IoU 0.50–0.95, mean precision, mean recall, and the harmonic mean of those two averages. Compare checkpoints on the same dataset split. Trained weights and benchmark results are absent from the repository, so evaluation requires a local checkpoint and matching dataset configuration.

## Inference

Run the OpenCV viewer with a local image or directory and a checkpoint. The confidence threshold defaults to 0.5. The viewer requires a graphical session.

```bash
python -m src.inference --source path/to/image.jpg --weights runs/Exp1/weights/best.pt --conf 0.5
```

For browser-based inference, keep at least one trained `.pt` checkpoint under `runs/`, then launch the app from the repository root. Select the checkpoint and confidence threshold in the sidebar and upload an image.

```bash
streamlit run app.py
```

The app draws detection boxes and estimates severity from the confidence-weighted area of the boxes. This is a visual heuristic. The displayed treatment text is general information and disease management decisions require expert review.
