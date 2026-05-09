"""Utility functions for crop disease inference and visualization."""

import cv2
import numpy as np


def extract_features(results, image_shape):
    """
    Extract detection features from YOLO results.

    Uses confidence-weighted area: low-confidence detections contribute
    proportionally less to the infected area ratio.  A binary mask prevents
    double-counting overlapping boxes.

    Args:
        results: YOLO prediction results.
        image_shape: Shape of the input image (H, W, C).

    Returns:
        tuple: (count, ratio) where count is the number of detected objects
               and ratio is the confidence-weighted percentage of image area
               covered by detections.
    """
    count = 0
    image_h, image_w = image_shape[:2]
    image_area = image_h * image_w

    # Floating-point mask: each pixel stores the max confidence that covers it.
    # This avoids double-counting overlapping boxes while still weighting by
    # confidence (a 40 % confidence box contributes 40 % of its pixel area).
    mask = np.zeros((image_h, image_w), dtype=np.float32)

    for result in results:
        boxes = result.boxes
        count += len(boxes)

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            conf = float(box.conf[0])
            # Keep the higher confidence where boxes overlap
            mask[y1:y2, x1:x2] = np.maximum(mask[y1:y2, x1:x2], conf)

    infected_area = float(np.sum(mask))
    ratio = (infected_area / image_area) * 100 if image_area > 0 else 0.0

    return count, ratio


def classify_severity(ratio, count=0):
    """
    Classify disease severity based on infection area ratio and detection count.

    The base decision comes from the area ratio.  A small density bonus is
    added when many small detections are present (many scattered spots are
    worse than one large spot at the same total area).

    Args:
        ratio: Percentage of image area covered by disease detections.
        count: Number of detected disease objects (default 0 keeps backward
               compatibility with callers that only pass ratio).

    Returns:
        str: Severity level — "Healthy", "Low", "Moderate", "High", or "Critical".
    """
    # Density bonus: each detection beyond the first adds a small bump.
    # Capped at 5 % so it can nudge a borderline case but never dominate.
    density_bonus = min(count * 0.5, 5.0) if count > 1 else 0.0
    score = ratio + density_bonus

    if score < 1:
        return "Healthy"
    elif score < 5:
        return "Low"
    elif score < 15:
        return "Moderate"
    elif score < 30:
        return "High"
    else:
        return "Critical"


def get_severity_color(severity):
    """Return a BGR color tuple for the given severity level."""
    colors = {
        "Healthy":  (0, 200, 0),
        "Low":      (0, 220, 220),
        "Moderate": (0, 165, 255),
        "High":     (0, 80, 255),
        "Critical": (0, 0, 255),
    }
    return colors.get(severity, (255, 255, 255))


def parse_disease_name(raw_name):
    """
    Extract a human-readable disease name from a YOLO class label.

    Handles the 'Plant___Disease' naming convention used by many
    crop-disease datasets.

    Args:
        raw_name: Raw class name from the model (e.g. "Tomato___Early_blight").

    Returns:
        str: Cleaned disease name (e.g. "Early blight").
    """
    return raw_name.split("___")[-1].replace("_", " ")


def draw_results(image, results, count, ratio, severity):
    """
    Draw bounding boxes and an info overlay on the image.

    Args:
        image: Input image as a numpy array (RGB).
        results: YOLO prediction results.
        count: Number of detected objects.
        ratio: Infection area percentage.
        severity: Severity classification string.

    Returns:
        numpy.ndarray: Annotated image (RGB).
    """
    output = image.copy()
    severity_color = get_severity_color(severity)

    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])

            raw_name = result.names.get(cls_id, f"Class {cls_id}")
            disease_name = parse_disease_name(raw_name)
            label = f"{disease_name} {conf:.0%}"

            # Draw bounding box
            cv2.rectangle(output, (x1, y1), (x2, y2), severity_color, 2)

            # Draw label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(output, (x1, y1 - th - 8), (x1 + tw + 4, y1), severity_color, -1)
            cv2.putText(output, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Draw info panel at bottom
    panel_h = 80
    h, w = output.shape[:2]
    overlay = output.copy()
    cv2.rectangle(overlay, (0, h - panel_h), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, output, 0.3, 0, output)

    info_lines = [
        f"Detected: {count} objects",
        f"Infection Area: {ratio:.2f}%",
        f"Severity: {severity}",
    ]
    y_offset = h - panel_h + 22
    for line in info_lines:
        cv2.putText(output, line, (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        y_offset += 22

    return output
