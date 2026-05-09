"""
Crop Disease Detection — Streamlit Web UI

Upload a crop leaf/fruit image and get instant disease detection,
severity classification, and treatment recommendations.
"""

import os
import streamlit as st
import numpy as np
from PIL import Image
import cv2
from ultralytics import YOLO
from src.utils import (
    extract_features,
    classify_severity,
    get_severity_color,
    parse_disease_name,
)

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Crop Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Global */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header */
    .main-header {
        background: linear-gradient(135deg, #065f46 0%, #047857 50%, #059669 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        color: white;
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        opacity: 0.85;
        font-size: 1rem;
    }

    /* Metric cards */
    .metric-card {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }
    .metric-card.warning {
        background: #fefce8;
        border-color: #fef08a;
    }
    .metric-card.danger {
        background: #fef2f2;
        border-color: #fecaca;
    }
    .metric-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        font-weight: 600;
        color: #6b7280;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #111827;
    }

    /* Severity badge */
    .severity-badge {
        display: inline-block;
        padding: 0.35rem 1rem;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .severity-healthy   { background: #dcfce7; color: #166534; }
    .severity-low        { background: #fef9c3; color: #854d0e; }
    .severity-moderate   { background: #ffedd5; color: #9a3412; }
    .severity-high       { background: #fee2e2; color: #991b1b; }
    .severity-critical   { background: #fecaca; color: #7f1d1d; }

    /* Detection table */
    .det-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.88rem;
    }
    .det-table th {
        text-align: left;
        padding: 0.5rem 0.75rem;
        background: #f9fafb;
        border-bottom: 2px solid #e5e7eb;
        font-weight: 600;
        color: #374151;
    }
    .det-table td {
        padding: 0.5rem 0.75rem;
        border-bottom: 1px solid #f3f4f6;
    }

    /* Upload area tweaks */
    [data-testid="stFileUploader"] {
        border: 2px dashed #a7f3d0;
        border-radius: 12px;
        padding: 1rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f0fdf4 0%, #ffffff 100%);
    }
    [data-testid="stSidebar"] * {
        color: #1f2937 !important;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4 {
        color: #065f46 !important;
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stSlider p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #374151 !important;
    }
    [data-testid="stSidebar"] .stSelectbox [data-testid="stMarkdownContainer"] {
        color: #111827 !important;
    }
    /* Sidebar select box text */
    [data-testid="stSidebar"] [data-baseweb="select"] {
        background: #ffffff;
        border: 1px solid #d1d5db;
        border-radius: 8px;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] * {
        color: #111827 !important;
    }
    /* Slider value */
    [data-testid="stSidebar"] .stSlider [data-testid="stTickBarMin"],
    [data-testid="stSidebar"] .stSlider [data-testid="stTickBarMax"],
    [data-testid="stSidebar"] .stSlider [data-testid="stThumbValue"] {
        color: #065f46 !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Model loading (cached)
# ---------------------------------------------------------------------------
DEFAULT_WEIGHTS = os.path.join("runs", "Exp1", "weights", "best.pt")


@st.cache_resource
def load_model(path: str):
    """Load YOLO model and cache it across reruns."""
    if not os.path.exists(path):
        return None
    return YOLO(path)


# ---------------------------------------------------------------------------
# Treatment recommendations (simple lookup)
# ---------------------------------------------------------------------------
TREATMENT_MAP = {
    "Anthracnose":       "Apply copper-based fungicide. Remove infected fruits. Ensure good air circulation.",
    "Antrhacnose":       "Apply copper-based fungicide. Remove infected fruits. Ensure good air circulation.",
    "Bacterial":         "Use copper hydroxide spray. Remove infected leaves. Avoid overhead watering.",
    "Mosaic_virus":      "Remove and destroy infected plants. Control aphid vectors. Use virus-free seeds.",
    "Cercospora":        "Apply chlorothalonil fungicide. Remove crop debris. Practice crop rotation.",
    "Colorado_potato":   "Handpick beetles. Apply Bacillus thuringiensis (Bt). Rotate crops yearly.",
    "Fruit_rot":         "Improve drainage. Apply fungicide at flowering. Remove infected fruits.",
    "Alternaria":        "Apply mancozeb fungicide. Remove lower infected leaves. Maintain proper spacing.",
    "Common_scab":       "Lower soil pH (5.0-5.2). Maintain consistent moisture. Use resistant varieties.",
    "Phytopthora":       "Apply metalaxyl fungicide. Remove infected plants. Improve field drainage.",
    "Early_blight":      "Apply chlorothalonil. Mulch around plants. Water at the base.",
    "Late_blight":       "Apply copper fungicide immediately. Destroy infected plants. Avoid wet foliage.",
    "Leaf_mold":         "Improve ventilation. Reduce humidity. Apply chlorothalonil fungicide.",
    "yellow_leaf_curl":  "Control whitefly vectors. Use reflective mulches. Remove infected plants.",
    "Healthy":           "No treatment needed. Continue regular care and monitoring.",
}


def get_treatment(class_name: str) -> str:
    """Return treatment advice for a detected disease."""
    for key, advice in TREATMENT_MAP.items():
        if key.lower().replace("_", " ") in class_name.lower():
            return advice
    if "healthy" in class_name.lower():
        return TREATMENT_MAP["Healthy"]
    return "Monitor the crop closely and consult an agronomist."


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Settings")

    # Model selection
    available_weights = []
    for root, dirs, files in os.walk("runs"):
        for f in files:
            if f.endswith(".pt"):
                available_weights.append(os.path.join(root, f))

    if not available_weights:
        st.warning("No trained weights found in `runs/`. Train a model first.")
        st.stop()

    weights_path = st.selectbox(
        "Model Weights",
        available_weights,
        index=available_weights.index(DEFAULT_WEIGHTS)
        if DEFAULT_WEIGHTS in available_weights
        else 0,
    )

    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.1,
        max_value=1.0,
        value=0.5,
        step=0.05,
    )

    st.markdown("---")
    st.markdown("### 📊 Model Info")
    st.caption(f"**Weights:** `{os.path.basename(weights_path)}`")
    st.caption(f"**Confidence:** `{conf_threshold}`")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("""
<div class="main-header">
    <h1>🌿 Disease Detector</h1>
    <p>Upload a plant leaf or fruit image for instant disease detection &amp; treatment recommendations</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Load Model
# ---------------------------------------------------------------------------
model = load_model(weights_path)
if model is None:
    st.error(f"Could not load model from `{weights_path}`. Please check the path.")
    st.stop()

# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------
uploaded = st.file_uploader(
    "Upload a crop image",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG, PNG",
)

if uploaded is None:
    # Show a helpful landing state
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### 📤 Upload")
        st.write("Upload a photo of a crop leaf or fruit from your device.")
    with col2:
        st.markdown("#### 🔍 Detect")
        st.write("The AI model scans for various disease classes.")
    with col3:
        st.markdown("#### 💊 Treat")
        st.write("Get severity assessment and treatment recommendations instantly.")
    st.stop()

# ---------------------------------------------------------------------------
# Process Image
# ---------------------------------------------------------------------------
image = Image.open(uploaded).convert("RGB")
image_np = np.array(image)
# YOLOv8 expects BGR arrays, so we must convert the RGB array
image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

with st.spinner("Analyzing image…"):
    results = model(image_bgr, conf=conf_threshold)
    count, ratio = extract_features(results, image_np.shape)
    severity = classify_severity(ratio, count)

# ---------------------------------------------------------------------------
# Annotated Image — reuse parse_disease_name from utils
# ---------------------------------------------------------------------------
severity_color_bgr = get_severity_color(severity)
sev_color_rgb = severity_color_bgr[::-1]

annotated = image_np.copy()
detections_list = []

for result in results:
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])

        raw_name = result.names.get(cls_id, f"Class {cls_id}")
        disease_name = parse_disease_name(raw_name)

        detections_list.append({
            "class": disease_name,
            "confidence": conf,
            "bbox": (x1, y1, x2, y2),
        })

        cv2.rectangle(annotated, (x1, y1), (x2, y2), sev_color_rgb, 2)
        label = f"{disease_name} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), sev_color_rgb, -1)
        cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

# ---------------------------------------------------------------------------
# Results Layout
# ---------------------------------------------------------------------------
severity_css = f"severity-{severity.lower()}"

# Metric cards
c1, c2, c3 = st.columns(3)
with c1:
    card_cls = "metric-card"
    st.markdown(f"""
    <div class="{card_cls}">
        <div class="metric-label">Detections</div>
        <div class="metric-value">{count}</div>
    </div>""", unsafe_allow_html=True)
with c2:
    card_cls = "metric-card" + (" warning" if ratio >= 5 else "")
    st.markdown(f"""
    <div class="{card_cls}">
        <div class="metric-label">Infection Area</div>
        <div class="metric-value">{ratio:.1f}%</div>
    </div>""", unsafe_allow_html=True)
with c3:
    card_cls = "metric-card" + (" danger" if severity in ("High", "Critical") else "")
    st.markdown(f"""
    <div class="{card_cls}">
        <div class="metric-label">Severity</div>
        <div class="metric-value"><span class="severity-badge {severity_css}">{severity}</span></div>
    </div>""", unsafe_allow_html=True)

st.markdown("")

# Image columns
col_orig, col_detect = st.columns(2)
with col_orig:
    st.markdown("##### Original Image")
    st.image(image, use_container_width=True)
with col_detect:
    st.markdown("##### Detection Results")
    st.image(annotated, use_container_width=True)

# ---------------------------------------------------------------------------
# Detections Table & Treatment
# ---------------------------------------------------------------------------
if detections_list:
    st.markdown("---")
    st.markdown("### 🩺 Detection Details & Treatment")

    table_rows = ""
    for d in sorted(detections_list, key=lambda x: -x["confidence"]):
        disease = d["class"]
        treatment = get_treatment(disease)
        table_rows += f"""
        <tr>
            <td>{disease}</td>
            <td>{d['confidence']:.0%}</td>
            <td style="font-size:0.82rem">{treatment}</td>
        </tr>"""

    st.markdown(f"""
    <table class="det-table">
        <thead>
            <tr><th>Disease</th><th>Confidence</th><th>Treatment</th></tr>
        </thead>
        <tbody>{table_rows}</tbody>
    </table>
    """, unsafe_allow_html=True)
else:
    st.info("No diseases detected in this image. The crop appears healthy! 🎉")
