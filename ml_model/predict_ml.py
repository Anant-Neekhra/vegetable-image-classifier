import cv2
import numpy as np
import pickle

# Load model
with open("../models/ml_model.pkl", "rb") as f:
    model = pickle.load(f)

IMG_SIZE = 32

def predict_image(img_path):
    image = cv2.imread(img_path)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    # Flatten
    image = image.reshape(1, -1)

    # Normalize
    image = image / 255.0

    prediction = model.predict(image)

    return prediction[0]


# TEST IMAGE
if __name__ == "__main__":
    img_path = "../data/vegetable/test/Tomato/1001.jpg"  # change image path

    result = predict_image(img_path)

    print("Prediction:", result)