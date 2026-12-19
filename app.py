from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

# Looks for the model next to this script. Prefers the new .keras format,
# falls back to the older .h5 file if that is all that exists.
BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [BASE_DIR / "model.keras", BASE_DIR / "model.h5"]

st.set_page_config(page_title="CIFAR-10 Image Classifier", page_icon="🖼️")


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    for path in MODEL_CANDIDATES:
        if path.exists():
            return tf.keras.models.load_model(path), path
    names = " or ".join(p.name for p in MODEL_CANDIDATES)
    raise FileNotFoundError(f"No {names} found in {BASE_DIR}")


def preprocess(image: Image.Image) -> np.ndarray:
    """Same preparation as training: RGB, 32x32, pixel values scaled to 0-1."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = ImageOps.fit(image, (32, 32), Image.LANCZOS)  # center-crop, then resize
    return np.asarray(image, dtype="float32") / 255.0


st.title("CIFAR-10 Image Classifier")
st.write("Upload a photo and the model will predict which of the ten classes it shows.")

try:
    model, model_path = load_model()
except Exception as e:
    st.error(f"The model could not be loaded from {BASE_DIR}: {e}")
    st.stop()

st.caption(f"Model: {model_path.name}")
st.caption("Classes: " + ", ".join(CLASSES))

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    try:
        image = Image.open(uploaded)
    except Exception:
        st.error("That file could not be read as an image.")
        st.stop()

    pixels = preprocess(image)

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Your upload", use_container_width=True)
    with col2:
        st.image(pixels, caption="What the model sees (32x32)", clamp=True, width=160)

    probs = model.predict(pixels[np.newaxis, ...], verbose=0)[0]
    top = int(np.argmax(probs))

    st.subheader(f"Prediction: {CLASSES[top]}")
    st.write(f"Confidence: **{probs[top] * 100:.1f}%**")

    if probs[top] < 0.5:
        st.warning("The model is not very confident. The photo may not fit any of the ten classes well.")

    st.write("Top 3 guesses")
    for i in np.argsort(probs)[::-1][:3]:
        st.write(f"{CLASSES[i]}: {probs[i] * 100:.1f}%")

    st.bar_chart({c: float(p) for c, p in zip(CLASSES, probs)})
