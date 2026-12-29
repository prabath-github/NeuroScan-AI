from pathlib import Path
from html import escape

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms


# -----------------------------------------------------------------------------
# Page configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="NeuroScan | BRISC2025",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -----------------------------------------------------------------------------
# Visual styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

      :root {
        --ink: #17233b;
        --muted: #68758d;
        --line: #e5eaf2;
        --panel: #ffffff;
        --canvas: #f5f7fb;
        --blue: #3b65d9;
        --teal: #0e9b91;
      }

      html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
      }
      .stApp {
        background:
          radial-gradient(circle at 8% 0%, rgba(80, 125, 225, .10), transparent 28rem),
          radial-gradient(circle at 95% 8%, rgba(14, 155, 145, .08), transparent 25rem),
          var(--canvas);
        color: var(--ink);
      }
      .block-container {
        max-width: 1180px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
      }
      [data-testid="stHeader"] { background: transparent; }

      .brand-row {
        display: flex;
        align-items: center;
        gap: .7rem;
        margin-bottom: 1.5rem;
      }
      .brand-mark {
        width: 43px;
        height: 43px;
        display: grid;
        place-items: center;
        border-radius: 14px;
        color: white;
        font-size: 1.35rem;
        background: linear-gradient(135deg, #355fd0, #18a49a);
        box-shadow: 0 8px 20px rgba(53, 95, 208, .22);
      }
      .brand-name {
        color: #253550;
        font: 800 1.04rem 'Manrope', sans-serif;
        letter-spacing: -.02em;
      }
      .brand-sub {
        color: #8792a6;
        font-size: .72rem;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin-top: 1px;
      }
      .hero {
        position: relative;
        overflow: hidden;
        padding: 2.25rem 2.35rem;
        border-radius: 26px;
        color: white;
        background: linear-gradient(115deg, #192c53 0%, #294e91 55%, #168c91 120%);
        box-shadow: 0 18px 42px rgba(31, 62, 117, .17);
        margin-bottom: 1.65rem;
      }
      .hero:after {
        content: "";
        position: absolute;
        width: 310px;
        height: 310px;
        border: 1px solid rgba(255,255,255,.13);
        border-radius: 50%;
        right: -75px;
        top: -155px;
        box-shadow: 0 0 0 36px rgba(255,255,255,.035), 0 0 0 75px rgba(255,255,255,.025);
      }
      .eyebrow {
        display: inline-flex;
        align-items: center;
        gap: .45rem;
        padding: .38rem .72rem;
        margin-bottom: .9rem;
        border: 1px solid rgba(255,255,255,.23);
        border-radius: 999px;
        color: #dce9ff;
        background: rgba(255,255,255,.09);
        font-size: .73rem;
        font-weight: 700;
        letter-spacing: .09em;
        text-transform: uppercase;
      }
      .hero h1 {
        margin: 0;
        max-width: 720px;
        color: white;
        font: 800 clamp(1.8rem, 4vw, 2.65rem)/1.15 'Manrope', sans-serif;
        letter-spacing: -.045em;
      }
      .hero p {
        max-width: 650px;
        margin: .9rem 0 0;
        color: #d8e3f7;
        font-size: 1rem;
        line-height: 1.65;
      }
      .section-kicker {
        margin: .25rem 0 .45rem;
        color: #71809a;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
      }
      .section-title {
        margin: 0 0 .45rem;
        color: #1d2d49;
        font: 800 1.35rem 'Manrope', sans-serif;
        letter-spacing: -.025em;
      }
      .section-description {
        margin: 0 0 1rem;
        color: var(--muted);
        font-size: .92rem;
        line-height: 1.55;
      }
      .panel {
        height: 100%;
        padding: 1.35rem 1.4rem;
        border: 1px solid var(--line);
        border-radius: 20px;
        background: rgba(255,255,255,.92);
        box-shadow: 0 8px 28px rgba(34, 52, 85, .045);
      }
      .panel-heading {
        display: flex;
        align-items: center;
        gap: .65rem;
        margin-bottom: .65rem;
        color: #253653;
        font: 700 1.02rem 'Manrope', sans-serif;
      }
      .panel-icon {
        display: grid;
        place-items: center;
        width: 34px;
        height: 34px;
        border-radius: 11px;
        color: #355fd0;
        background: #edf2ff;
        font-size: 1rem;
      }
      [data-testid="stFileUploader"] {
        padding: .4rem;
        border: 1px dashed #b9c8e3;
        border-radius: 15px;
        background: #f8faff;
      }
      [data-testid="stFileUploader"] section {
        border: 0;
      }
      [data-testid="stFileUploader"] button {
        border-radius: 9px;
      }
      .uploaded-label {
        margin: .9rem 0 .35rem;
        color: #8090a9;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .1em;
        text-transform: uppercase;
      }
      .file-name {
        overflow-wrap: anywhere;
        color: #263754;
        font-weight: 700;
        font-size: .9rem;
      }
      .result-card {
        padding: 1.55rem 1.6rem;
        border: 1px solid #dfe7f5;
        border-radius: 20px;
        background: linear-gradient(145deg, #ffffff 0%, #f5f8ff 100%);
        box-shadow: 0 10px 30px rgba(38, 73, 139, .07);
      }
      .result-label {
        color: #74839c;
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .12em;
        text-transform: uppercase;
      }
      .tumor-type {
        margin: .35rem 0 1rem;
        color: #1c3157;
        font: 800 clamp(1.7rem, 3vw, 2.25rem)/1.15 'Manrope', sans-serif;
        letter-spacing: -.035em;
      }
      .result-divider {
        height: 1px;
        margin: 1rem 0;
        background: #e4eaf4;
      }
      .probability-number {
        color: #315dc7;
        font: 800 2.2rem 'Manrope', sans-serif;
        letter-spacing: -.04em;
      }
      .probability-caption {
        margin-top: .05rem;
        color: #7a879c;
        font-size: .82rem;
      }
      .model-chip {
        display: inline-flex;
        align-items: center;
        gap: .4rem;
        padding: .4rem .7rem;
        border: 1px solid #d9e5f7;
        border-radius: 999px;
        color: #48618c;
        background: #f2f6fd;
        font-size: .75rem;
        font-weight: 700;
      }
      .fine-print {
        color: #7d899d;
        font-size: .76rem;
        line-height: 1.55;
      }
      .medical-note {
        padding: 1rem 1.15rem;
        border: 1px solid #f0dcae;
        border-left: 4px solid #d79b35;
        border-radius: 13px;
        color: #705522;
        background: #fff9eb;
        font-size: .86rem;
        line-height: 1.6;
      }
      .medical-note strong { color: #5e4518; }
      .footer {
        margin-top: 1.8rem;
        padding-top: 1rem;
        border-top: 1px solid #e3e8f0;
        color: #8994a7;
        font-size: .75rem;
        line-height: 1.6;
      }
      div[data-testid="stAlert"] { border-radius: 13px; }
      @media (max-width: 700px) {
        .block-container { padding: 1rem 1rem 2rem; }
        .hero { padding: 1.55rem; border-radius: 20px; }
        .panel { padding: 1.1rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="brand-row">
      <div class="brand-mark">✳</div>
      <div>
        <div class="brand-name">NeuroScan</div>
        <div class="brand-sub">BRISC2025 · AI research interface</div>
      </div>
    </div>
    <div class="hero">
      <div class="eyebrow">🧠 &nbsp; Brain MRI analysis</div>
      <h1>Explore an AI-assisted MRI classification result.</h1>
      <p>Upload a brain MRI image to view the tumor category predicted by your trained EfficientNet-B1 research model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Checkpoint location and optional advanced setting
# -----------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = PROJECT_DIR / "outputs" / "efficientnet_b1_classifier_best.pt"

with st.expander("Model configuration", expanded=False):
    checkpoint_text = st.text_input(
        "Classifier model file",
        value=str(DEFAULT_CHECKPOINT),
        help="Choose your saved efficientnet_b1_classifier_best.pt file.",
    )
    st.caption("Architecture: EfficientNet-B1 · Input size and class order are read from the saved checkpoint.")

checkpoint_path = Path(checkpoint_text).expanduser()


# -----------------------------------------------------------------------------
# Load saved model
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the trained MRI classification model...")
def load_classifier(checkpoint_file: str, checkpoint_mtime: float):
    del checkpoint_mtime

    path = Path(checkpoint_file)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    if "model_state_dict" not in checkpoint:
        raise KeyError("The selected file is not a compatible classifier checkpoint.")

    classes = checkpoint.get("classes")
    if not classes or not isinstance(classes, (list, tuple)):
        raise ValueError("The checkpoint does not contain a valid class list.")

    input_size = int(checkpoint.get("input_size", 224))

    # Keep this architecture identical to build_classifier() in brisc_pipeline.py.
    model = models.efficientnet_b1(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, list(classes), input_size, device


def classify_image(image: Image.Image, model, class_names, input_size: int, device):
    """Apply the same evaluation preprocessing used by the training pipeline."""
    image = ImageOps.exif_transpose(image).convert("RGB")

    image_transform = transforms.Compose(
        [
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )

    input_tensor = image_transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        confidence, predicted_index = torch.max(probabilities, dim=0)

    predicted_class = class_names[int(predicted_index.item())]
    probability_percent = float(confidence.item()) * 100.0
    return predicted_class, probability_percent


# -----------------------------------------------------------------------------
# Model status
# -----------------------------------------------------------------------------
if not checkpoint_path.is_file():
    st.error(
        f"The classifier model file was not found: `{checkpoint_path}`. "
        "Place `efficientnet_b1_classifier_best.pt` in the `outputs` folder, "
        "or set its full path under Model configuration."
    )
    st.stop()

try:
    model, class_names, input_size, device = load_classifier(
        str(checkpoint_path.resolve()), checkpoint_path.stat().st_mtime
    )
except Exception as exc:
    st.error(f"The classification model could not be loaded: {exc}")
    st.stop()

status_col1, status_col2, status_col3 = st.columns([1, 1, 2])
with status_col1:
    st.markdown('<span class="model-chip">● &nbsp; Model ready</span>', unsafe_allow_html=True)
with status_col2:
    st.markdown('<span class="model-chip">EfficientNet-B1</span>', unsafe_allow_html=True)
with status_col3:
    st.markdown(
        f'<span class="fine-print">Running on {str(device).upper()} · Image size {input_size} × {input_size}</span>',
        unsafe_allow_html=True,
    )

st.write("")


# -----------------------------------------------------------------------------
# Upload and result area
# -----------------------------------------------------------------------------
left_col, right_col = st.columns([1.02, 0.98], gap="large")

with left_col:
    st.markdown('<div class="section-kicker">Step 01</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Upload MRI scan</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-description">Choose a clear JPG, JPEG or PNG brain MRI image to analyse.</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(
            '<div class="panel-heading"><span class="panel-icon">↑</span> Select an image</div>',
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Drag and drop your scan here, or browse files",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
            label_visibility="collapsed",
            help="Supported formats: JPG, JPEG and PNG.",
        )

        if uploaded_file is None:
            st.markdown(
                '<p class="fine-print">Accepted formats: JPG · JPEG · PNG</p>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<div class="uploaded-label">Selected file</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="file-name">{escape(uploaded_file.name)}</div>',
                unsafe_allow_html=True,
            )

    if uploaded_file is not None:
        try:
            uploaded_image = Image.open(uploaded_file)
            uploaded_image = ImageOps.exif_transpose(uploaded_image).convert("RGB")
            st.image(uploaded_image, caption="Uploaded MRI image", use_container_width=True)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            st.error(f"This file could not be read as an image: {exc}")
            st.stop()

with right_col:
    st.markdown('<div class="section-kicker">Step 02</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Analysis result</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-description">The model’s top predicted category and its score will appear here.</div>',
        unsafe_allow_html=True,
    )

    if uploaded_file is None:
        with st.container(border=True):
            st.markdown(
                """
                <div style="padding:2.1rem .6rem; text-align:center;">
                  <div style="font-size:2.5rem; margin-bottom:.8rem;">◉</div>
                  <div style="color:#304363; font:700 1.05rem 'Manrope',sans-serif;">Awaiting MRI image</div>
                  <div style="color:#8793a7; font-size:.85rem; margin-top:.45rem;">Your model output will be shown in this panel.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        try:
            with st.spinner("Analysing image..."):
                predicted_class, probability = classify_image(
                    uploaded_image, model, class_names, input_size, device
                )

            display_class = escape(predicted_class.replace("_", " ").title())
            safe_probability = min(max(probability / 100.0, 0.0), 1.0)

            st.markdown(
                f"""
                <div class="result-card">
                  <div class="result-label">Predicted tumor type</div>
                  <div class="tumor-type">{display_class}</div>
                  <div class="result-divider"></div>
                  <div class="result-label">Model-estimated probability</div>
                  <div class="probability-number">{probability:.2f}%</div>
                  <div class="probability-caption">Top class score from the model</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(safe_probability)
            st.markdown(
                '<p class="fine-print">This percentage is derived from the model’s softmax output. It is not a calibrated clinical probability and does not indicate diagnostic certainty.</p>',
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.error(f"The image could not be analysed: {exc}")

st.write("")
st.markdown(
    """
    <div class="medical-note">
      <strong>Medical &amp; safety notice</strong><br>
      This AI model is a research and educational prototype, not a clinically validated medical device.
      Its output may be incorrect or overconfident and must not be used to diagnose or rule out a tumor,
      guide treatment, or delay care. A qualified radiologist or other appropriate medical professional
      must interpret MRI findings and make clinical decisions.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="footer">
      <strong>NeuroScan · BRISC2025 research interface</strong><br>
      Model: EfficientNet-B1 · Supported image formats: JPG, JPEG, PNG.<br>
      Privacy: In this local setup, images are processed by the app running on your computer. If you deploy the app to a server, uploaded images are sent to that server; do not upload identifiable patient data without appropriate privacy and security safeguards.
    </div>
    """,
    unsafe_allow_html=True,
)
