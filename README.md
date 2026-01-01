# Handwritten Digit Recognition

Files:
- `train_model.py` — Script to train a classifier (uses scikit-learn RandomForest by default). Reads `train.csv`.
- `model_utils.py` — Utility functions: data loading, preprocessing, saving/loading model.
- `app.py` — Streamlit app to interact with the trained model (upload image, draw, predict).
- `requirements.txt` — Python packages needed.
- `sample_predict.ipynb` — small notebook showing how to use the model (optional).

Usage:
1. Install requirements:
   ```
   pip install -r requirements.txt
   ```
2. Train model:
   ```
   python train_model.py --train_csv path/to/train.csv --output model.joblib
   ```
   (Or set `--model_type cnn` to train a Keras CNN; see comments in script.)
3. Run Streamlit app:
   ```
   streamlit run app.py -- --model model.joblib
   ```

Notes:
- The training script automatically detects whether the CSV has a `label` column.
- If you want to use a CNN, install `tensorflow` and set `--model_type cnn`.
