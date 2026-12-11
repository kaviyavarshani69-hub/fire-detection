
import cv2
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path
from collections import deque

from fire_images import resize_image, score_to_prediction

# Load trained CNN model
MODEL_PATH = Path("models/fire_detection_cnn.keras")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# Open webcam
camera = cv2.VideoCapture(0)

# Camera settings
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
camera.set(cv2.CAP_PROP_BRIGHTNESS, 150)
camera.set(cv2.CAP_PROP_AUTOFOCUS, 1)

if not camera.isOpened():
    print("Camera not detected!")
    exit()

print("Camera started. Press Q to quit.")

# Store recent predictions for stability
prediction_history = deque(maxlen=10)

while True:

    ret, frame = camera.read()

    if not ret:
        print("Unable to read camera")
        break

    # Improve brightness and contrast
    frame = cv2.convertScaleAbs(
    frame,
    alpha=1.0,
    beta=0
)

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Convert to PIL image
    image = Image.fromarray(rgb_frame)

    # Resize image to 96 x 96
    processed_image = resize_image(image)

    # Add batch dimension
    input_image = np.expand_dims(
        processed_image,
        axis=0
    )

    # CNN prediction
    fire_score = float(
        model(input_image, training=False).numpy()[0][0]
    )

    # Store prediction
    prediction_history.append(fire_score)

    # Calculate average prediction
    stable_score = np.mean(prediction_history)

    # Get final prediction
    label, confidence = score_to_prediction(stable_score)

    # Set display color
    if stable_score > 0.5:
        color = (0, 0, 255)
    else:
        color = (0, 255, 0)

    # Display prediction
    cv2.putText(
        frame,
        f"{label}: {confidence:.2%}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    # Display camera
    cv2.imshow(
        "Forest Fire Detection",
        frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release camera
camera.release()
cv2.destroyAllWindows()

