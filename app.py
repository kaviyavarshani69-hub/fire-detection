"""Preview one uploaded photo and classify it using the saved fire CNN."""

import math

import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError

from fire_images import MODEL_PATH, open_rgb, resize_image, score_to_prediction

st.set_page_config(page_title="Fire Detection")
st.title("Fire Detection")
st.caption("Educational prototype. Use certified fire detection systems for safety-critical monitoring.")


@st.cache_resource(max_entries=1)
def load_classifier(model_path, revision):
    """Reuse the model across uploads. The file timestamp invalidates the cache."""
    return tf.keras.models.load_model(model_path, compile=False)


upload = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if upload is None:
    st.stop()

try:
    image = open_rgb(upload)
except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
    st.error("This image could not be opened. Try a valid JPG or PNG.")
    st.stop()

st.image(ImageOps.contain(image, (900, 600)), caption="Uploaded image")

if not MODEL_PATH.is_file():
    st.info("Run notebook step 8 to create models/fire_detection_cnn.keras.")
    st.stop()

try:
    classifier = load_classifier(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
except (OSError, ValueError, TypeError):
    st.error("The saved model could not be loaded. Resave it in notebook step 8.")
    st.stop()

# The new axis turns a single RGB image into a batch of one.
batch = resize_image(image)[None, ...]
with st.spinner("Classifying image…"):
    fire_score = float(classifier(batch, training=False).numpy()[0, 0])

if not math.isfinite(fire_score) or not 0 <= fire_score <= 1:
    st.error("The model returned an invalid score. Resave a trained model and try again.")
    st.stop()

label, confidence = score_to_prediction(fire_score)
icon = "🔴" if fire_score > 0.5 else "🟢"
st.subheader(f"{icon} {label}")
st.write(f"**Confidence:** {confidence:.1%}")

