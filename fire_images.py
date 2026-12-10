"""Shared image preprocessing and class labels for training and prediction."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "fire_detection_cnn.keras"
IMAGE_SHAPE = (96, 96, 3)
CLASS_FOLDERS = ("nofire", "fire")
CLASS_LABELS = ("No Fire Detected", "Fire Detected")


def open_rgb(source):
    """Open a path or file-like object and return an upright RGB image."""
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def resize_image(image):
    """Return 96 × 96 RGB pixels. The saved CNN handles normalization."""
    height, width, _ = IMAGE_SHAPE
    return np.asarray(image.resize((width, height), Image.Resampling.BILINEAR))


def score_to_prediction(fire_score):
    """Select a class from the CNN's single sigmoid output."""
    if fire_score > 0.5:
        return CLASS_LABELS[1], fire_score
    return CLASS_LABELS[0], 1.0 - fire_score

