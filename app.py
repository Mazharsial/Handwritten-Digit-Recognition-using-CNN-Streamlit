"""Streamlit app for Handwritten Digit Recognition (CNN-compatible).

Run:
    streamlit run app.py -- --model models/cnn_model.h5
"""

import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import argparse
import os
import joblib
from model_utils import load_model

st.set_page_config(page_title='🖊️ Digit Recognizer', layout='centered')

# ---------------- Argument Parser ----------------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=r'C:\Users\AIMS TECH\OneDrive\Desktop\Handwritten_Digit_Recognition_Project\cnn_model.h5')
    args, _ = parser.parse_known_args()
    return args

args = parse_args()
MODEL_PATH = args.model

# ---------------- Page Layout ----------------
st.title('🧠 Handwritten Digit Recognizer (CNN Model)')
st.write('Upload an image of a handwritten digit (0–9) to see predictions.')

uploaded = st.file_uploader("📤 Upload a digit image (PNG/JPG)", type=["png", "jpg", "jpeg"])

# ---------------- Load Model ----------------
model = None
if os.path.exists(MODEL_PATH):
    try:
        model = load_model(MODEL_PATH)
        st.success(f"✅ Model loaded from `{MODEL_PATH}`")
    except Exception as e:
        st.error(f"Error loading model: {e}")
else:
    st.warning(f"⚠️ Model not found at `{MODEL_PATH}`. Please train the CNN model first.")

# ---------------- Image Preprocessing ----------------
def prepare_for_predict(pil_img: Image.Image):
    """Convert image to normalized (28x28x1) array for CNN model."""
    # Convert to grayscale and invert
    img = ImageOps.invert(pil_img.convert('L')).resize((28, 28), Image.Resampling.LANCZOS)
    data = np.array(img).astype('float32') / 255.0
    return data.reshape(1, 28, 28, 1)

# ---------------- Prediction ----------------
if uploaded:
    input_image = Image.open(uploaded)
    st.image(input_image, caption="🖼️ Uploaded Image", width=200)

    if st.button("🔍 Predict"):
        if model is None:
            st.error("No model loaded. Please train or provide a valid CNN model path.")
        else:
            x = prepare_for_predict(input_image)

            try:
                # For CNN model (TensorFlow/Keras)
                probs = model.predict(x)[0]
                pred = int(np.argmax(probs))

                st.subheader(f"✅ Prediction: **{pred}**")
                st.bar_chart(probs)

                # Show Top 3 predictions
                st.write("### 🏆 Top 3 Predictions:")
                top3_idx = np.argsort(probs)[-3:][::-1]
                for i in top3_idx:
                    st.write(f"**{i}:** {probs[i]:.3f}")

            except Exception as e:
                st.error(f"Prediction failed: {e}")
else:
    st.info("👆 Upload a digit image to start prediction.")
