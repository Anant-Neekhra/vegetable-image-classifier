import sys
import os

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
from dl_model.predict import predict_image
from PIL import Image

# App title
st.title("🥦 Vegetable Image Classifier")

st.write("Upload an image of a vegetable and the model will predict its class.")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open image
    image = Image.open(uploaded_file)

    # Display image
    st.image(image, caption="Uploaded Image", width="stretch")

    try:
        # Prediction
        result = predict_image(image)

        # Show result
        st.subheader("Prediction")
        st.success(f"🥦 {result.upper()}")

    except Exception as e:
        st.error(f"Error: {e}")