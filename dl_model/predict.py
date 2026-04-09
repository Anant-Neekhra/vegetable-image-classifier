import numpy as np
import cv2
from tensorflow.keras.models import load_model
import os

# Get base directory (dl_model folder)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Correct model path (ABSOLUTE)
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "dl_model.h5")

# Load model
model = load_model(MODEL_PATH)

IMG_SIZE = 224

# Class labels
TRAIN_DIR = os.path.join(BASE_DIR, "..", "data", "vegetable", "train")
class_names = sorted(os.listdir(TRAIN_DIR))


def predict_image(image):
    from PIL import Image

    image = image.convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image = np.array(image)

    image = image / 255.0
    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image)

    predicted_class = class_names[np.argmax(prediction)]

    return predicted_class


# TEST (optional)
if __name__ == "__main__":
    folder = os.path.join(BASE_DIR, "..", "data", "vegetable", "test", "tomato")
    img_name = os.listdir(folder)[0]
    img_path = os.path.join(folder, img_name)

    result = predict_image(img_path)

    print("Image:", img_name)
    print("Prediction:", result)