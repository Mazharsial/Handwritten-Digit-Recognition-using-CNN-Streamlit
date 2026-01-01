"""
model_utils.py
Utility functions for Handwritten Digit Recognition Project.

Includes:
- load_model(): automatically loads Keras (.h5 / .keras) or sklearn (.pkl) models
- load_csv_autodetect(): reads MNIST-like CSVs (with label column)
- normalize_pixels(): scales pixel values between 0–1
"""

import os
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model as keras_load_model


# ---------------- Model Loader ----------------
def load_model(model_path):
    """
    Load a model automatically depending on its file type.

    Supported:
        - .h5 or .keras → TensorFlow / Keras model
        - .pkl → joblib (sklearn) model
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"❌ Model not found at: {model_path}")

    try:
        if model_path.endswith(('.h5', '.keras')):
            print(f"🔹 Loading Keras model from: {model_path}")
            return keras_load_model(model_path)
        elif model_path.endswith('.pkl'):
            print(f"🔹 Loading scikit-learn model from: {model_path}")
            return joblib.load(model_path)
        else:
            raise ValueError(f"Unsupported model format: {model_path}")
    except Exception as e:
        raise RuntimeError(f"Failed to load model — {e}")


# ---------------- CSV Loader ----------------
def load_csv_autodetect(csv_path):
    """
    Load MNIST-style CSV where:
        - First column = label (digits 0–9)
        - Remaining columns = pixel values (784 per image)

    Returns:
        X (np.ndarray): pixel data
        y (np.ndarray): labels
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"❌ CSV file not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"📄 CSV loaded: {df.shape[0]} samples, {df.shape[1]} columns")

    # Detect label column automatically
    label_col = None
    for possible_col in ['label', 'Label', 'target', 'y']:
        if possible_col in df.columns:
            label_col = possible_col
            break

    if label_col:
        y = df[label_col].values
        X = df.drop(columns=[label_col]).values
    else:
        # Assume first column is label if not explicitly named
        y = df.iloc[:, 0].values
        X = df.iloc[:, 1:].values

    return X, y


# ---------------- Normalization Helper ----------------
def normalize_pixels(X):
    """
    Normalize image pixel values from [0, 255] → [0.0, 1.0]
    """
    X = np.asarray(X, dtype='float32')
    return X / 255.0
