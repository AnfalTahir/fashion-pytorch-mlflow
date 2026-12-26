import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision import models
from torchvision.models import detection as tv_detection
from model import CLASSES, FashionCNN

st.set_page_config(page_title="Fashion Classifier", layout="centered")

# Pastel UI styling with high-contrast readable text
st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #fdf8fb 0%, #f4f7fc 55%, #f6fbf8 100%);
            color: #241d33;
        }
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3 {
            color: #2d2240 !important;
            letter-spacing: -0.02em;
        }
        label, .stRadio label, .stCheckbox label,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stMarkdownContainer"] p,
        .stRadio div[role="radiogroup"] label span,
        .stCheckbox label span {
            color: #2b233a !important;
            font-weight: 500;
        }
        .pastel-hero {
            background: #ffffff;
            border: 1px solid #dfd2ee;
            border-radius: 20px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 10px 28px rgba(92, 71, 122, 0.08);
        }
        .pastel-pill {
            display: inline-block;
            background: #e6d8f7;
            color: #463166;
            font-size: 0.82rem;
            font-weight: 700;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: #f6f0fc !important;
            border: 1.5px dashed #9d82c7 !important;
            border-radius: 16px !important;
        }
        [data-testid="stFileUploaderDropzone"] span,
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzone"] div {
            color: #3c324d !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background-color: #5b4282 !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 10px !important;
        }
        [data-testid="stAlert"] {
            border-radius: 14px !important;
            border: 1px solid rgba(70, 49, 102, 0.2) !important;
        }
        div[data-testid="stImage"] img {
            border-radius: 14px;
            box-shadow: 0 6px 18px rgba(45, 34, 64, 0.1);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="pastel-hero">
        <div class="pastel-pill">PyTorch + MLflow + Optuna</div>
        <h1 style="margin:0;">Fashion Product Classifier</h1>
        <p style="margin:0.35rem 0 0; color:#4f4661 !important;">
            Single-item recognition with a MobileNetV2 gatekeeper and multi-item outfit detection.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

FASHION_IMAGENET_KEYWORDS = (
    "backpack", "bag", "purse", "wallet", "briefcase", "duffel", "mailbag",
    "shoe", "boot", "loafer", "sandal", "clog", "sneaker", "slipper", "running_shoe",
    "jersey", "cardigan", "sweater", "abaya", "jean", "miniskirt", "gown",
    "suit", "trench", "poncho", "kimono", "sarong", "stole", "shawl", "tie",
    "sunglass", "hat", "bonnet", "sombrero", "cowboy_hat", "apron", "sock",
    "trouser", "cloak", "overskirt", "maillot", "bikini", "brassiere", "coat",
)

IMAGENET_TO_FASHION_MNIST = {
    "backpack": 8,       # Bag
    "bag": 8,            # Bag
    "purse": 8,          # Bag
    "wallet": 8,         # Bag
    "briefcase": 8,      # Bag
    "duffel": 8,         # Bag
    "mailbag": 8,        # Bag
    "handbag": 8,        # Bag
    "sandal": 5,         # Sandal
    "clog": 5,           # Sandal
    "sneaker": 7,        # Sneaker
    "running_shoe": 7,   # Sneaker
    "shoe": 7,           # Sneaker
    "boot": 9,           # Ankle boot
    "loafer": 7,         # Sneaker
    "slipper": 5,        # Sandal
    "jersey": 0,         # T-shirt/top
    "t-shirt": 0,        # T-shirt/top
    "brassiere": 0,      # T-shirt/top
    "maillot": 0,        # T-shirt/top
    "bikini": 0,         # T-shirt/top
    "jean": 1,           # Trouser
    "trouser": 1,        # Trouser
    "cardigan": 2,       # Pullover
    "sweater": 2,        # Pullover
    "gown": 3,           # Dress
    "miniskirt": 3,      # Dress
    "overskirt": 3,      # Dress
    "abaya": 3,          # Dress
    "suit": 4,           # Coat
    "trench": 4,         # Coat
    "poncho": 4,         # Coat
    "cloak": 4,          # Coat
    "coat": 4,           # Coat
    "shirt": 6,          # Shirt
    "tie": 6,            # Shirt
    "sock": 7,           # Sneaker (closest fallback in 10-class set)
}

COCO_RELEVANT_LABELS = {"person", "backpack", "handbag", "tie", "suitcase", "umbrella"}

COCO_FALLBACK_CATEGORIES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant", "N/A", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "N/A", "backpack", "umbrella", "N/A",
    "N/A", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "N/A", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "N/A", "dining table", "N/A", "N/A", "toilet", "N/A", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster",
    "sink", "refrigerator", "N/A", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


@st.cache_resource
def load_fashion_model():
    device = torch.device("cpu")
    model = FashionCNN()
    model.load_state_dict(torch.load("best_fashion_model.pt", map_location=device))
    model.eval()
    return model


@st.cache_resource
def load_gatekeeper():
    try:
        weights = models.MobileNet_V2_Weights.DEFAULT
        gate = models.mobilenet_v2(weights=weights)
        gate.eval()
        preprocess = weights.transforms()
        categories = weights.meta["categories"]
        return gate, preprocess, categories, None
    except Exception as e:
        return None, None, None, str(e)


@st.cache_resource
def load_outfit_detector():
    errors = []
    for weights_attr in (
        "FasterRCNN_MobileNet_V3_Large_320_FPN_Weights",
        "FasterRCNN_MobileNet_V3_Large_FPN_Weights",
    ):
        weights_cls = getattr(tv_detection, weights_attr, None)
        if weights_cls is not None:
            try:
                weights = weights_cls.DEFAULT
                detector = tv_detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights)
                detector.eval()
                preprocess = weights.transforms()
                categories = weights.meta.get("categories", COCO_FALLBACK_CATEGORIES)
                return detector, preprocess, categories, None
            except Exception as e:
                errors.append(f"{weights_attr}: {e}")

    try:
        detector = tv_detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights="DEFAULT")
        detector.eval()
        return detector, None, COCO_FALLBACK_CATEGORIES, None
    except Exception as e:
        errors.append(f"weights='DEFAULT': {e}")

    return None, None, None, " | ".join(errors)


def gatekeeper_analysis(pil_rgb: Image.Image):
    gate, preprocess, categories, err = load_gatekeeper()
    if gate is None:
        return None, f"Gatekeeper unavailable ({err})", np.zeros(len(CLASSES), dtype=np.float32)

    with torch.no_grad():
        x = preprocess(pil_rgb).unsqueeze(0)
        probs = torch.softmax(gate(x), dim=1).squeeze()
        top_probs, top_idxs = torch.topk(probs, k=5)

    top_label = categories[int(top_idxs[0])].lower()
    top_conf = float(top_probs[0])
    matched = any(k in top_label for k in FASHION_IMAGENET_KEYWORDS)

    prior = np.zeros(len(CLASSES), dtype=np.float32)
    for p, idx in zip(top_probs.numpy(), top_idxs.numpy()):
        lbl = categories[int(idx)].lower()
        for kw, fashion_idx in IMAGENET_TO_FASHION_MNIST.items():
            if kw in lbl:
                prior[fashion_idx] = max(prior[fashion_idx], float(p))

    return matched, f"{top_label} ({top_conf:.1%})", prior


def preprocess_fashion_image(uploaded_file, invert: bool = True):
    rgb = Image.open(uploaded_file).convert("RGB")
    orig = rgb.convert("L")
    img = ImageOps.invert(orig) if invert else orig

    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)

    w, h = img.size
    side = max(w, h)
    pad = int(side * 0.15)
    canvas = Image.new("L", (side + 2 * pad, side + 2 * pad), color=0)
    offset = ((canvas.width - w) // 2, (canvas.height - h) // 2)
    canvas.paste(img, offset)

    img_28 = canvas.resize((28, 28), Image.Resampling.BILINEAR)
    arr = np.array(img_28, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    tensor = torch.tensor(arr).unsqueeze(0).unsqueeze(0)
    return rgb, orig, img_28, tensor


def detect_outfit_items(pil_rgb: Image.Image, score_thresh: float = 0.50):
    detector, preprocess, categories, err = load_outfit_detector()
    if detector is None:
        return None, f"Object detector could not be loaded: {err}"

    with torch.no_grad():
        if preprocess is not None:
            x = preprocess(pil_rgb)
        else:
            arr = np.array(pil_rgb, dtype=np.float32) / 255.0
            x = torch.from_numpy(arr).permute(2, 0, 1)
        out = detector([x])[0]

    boxes = out["boxes"].cpu().numpy()
    labels = out["labels"].cpu().numpy()
    scores = out["scores"].cpu().numpy()

    detections = []
    annotated = pil_rgb.copy()
    draw = ImageDraw.Draw(annotated)

    for box, lbl_idx, score in zip(boxes, labels, scores):
        idx = int(lbl_idx)
        name = categories[idx].lower() if idx < len(categories) else str(idx)
        if score >= score_thresh and name in COCO_RELEVANT_LABELS:
            x1, y1, x2, y2 = [float(v) for v in box]
            detections.append((name, float(score), (x1, y1, x2, y2)))
            draw.rectangle([x1, y1, x2, y2], outline="#7c5cbf", width=3)
            draw.text((x1 + 4, max(0, y1 - 14)), f"{name} {score:.0%}", fill="#7c5cbf")

    return detections, annotated


mode = st.radio(
    "Mode",
    ["Single Item (Fashion-MNIST CNN)", "Outfit / Multi-Item (Detector)"],
    horizontal=True,
)

uploaded = st.file_uploader("Upload an image (PNG/JPG)", type=["png", "jpg", "jpeg"])

if mode == "Single Item (Fashion-MNIST CNN)":
    invert = st.checkbox("Invert colors (check this if your image has a white background)", value=True)
    use_hybrid = st.checkbox("Use MobileNetV2 prior for real-world photos", value=True)
    try:
        model = load_fashion_model()
        loaded = True
    except Exception:
        loaded = False

    if uploaded and loaded:
        rgb, orig, img_28, tensor = preprocess_fashion_image(uploaded, invert=invert)

        col1, col2 = st.columns(2)
        with col1:
            st.image(orig, caption="Uploaded image", width=180)
        with col2:
            st.image(img_28, caption="28x28 padded input", width=180)

        is_fashion, gate_info, prior = gatekeeper_analysis(rgb)
        if is_fashion is None:
            st.error(f"Error: {gate_info}. Prediction was stopped.")
            st.stop()
        if is_fashion is False:
            st.error(
                f"Error: This image does not appear to be a fashion or clothing item "
                f"(detected: {gate_info}). Prediction was stopped."
            )
            st.stop()

        with torch.no_grad():
            cnn_probs = torch.softmax(model(tensor), dim=1).squeeze().numpy()

        if use_hybrid and prior.sum() > 0:
            prior_norm = prior / prior.sum()
            probs = 0.35 * cnn_probs + 0.65 * prior_norm
            probs = probs / probs.sum()
        else:
            probs = cnn_probs

        top3 = np.argsort(probs)[::-1][:3]
        pred_idx = int(top3[0])

        if probs[pred_idx] < 0.25:
            st.error("Error: Prediction confidence is too low to show a reliable class.")
            st.stop()

        st.success(f"Prediction: **{CLASSES[pred_idx]}** ({probs[pred_idx]:.2%} confidence)")
        if probs[pred_idx] < 0.55 or (probs[top3[0]] - probs[top3[1]]) < 0.12:
            st.warning("Model is uncertain — try a single centered item with a clean background.")

        st.subheader("Top 3 Predictions")
        for i in top3:
            st.write(f"- **{CLASSES[i]}**: {probs[i]:.2%}")
    elif not loaded:
        st.warning("Run `train.py` first to generate `best_fashion_model.pt`.")

else:
    if uploaded:
        rgb = Image.open(uploaded).convert("RGB")
        detections, result = detect_outfit_items(rgb)

        if detections is None:
            st.error(f"Error: {result}")
            st.stop()

        if len(detections) == 0:
            st.error("Error: No person or relevant fashion/accessory items were detected in this image.")
            st.stop()

        st.image(result, caption="Detected items", width="stretch")
        st.subheader("Detected Items")
        for name, score, _ in detections:
            st.write(f"- **{name}**: {score:.1%}")
        st.caption(
            "Note: Standard COCO detectors identify broad categories (like person, handbag, backpack), "
            "not fine-grained shoes or shirt types."
        )
