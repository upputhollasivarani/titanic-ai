# Titanic Survival Predictor

## Project files
- `app.py` — Streamlit user interface and prediction.
- `train_model.py` — trains Logistic Regression and creates the model files.
- `requirements.txt` — required Python packages.

## Run in VS Code (Windows)
1. Extract this ZIP file.
2. In VS Code, choose **File → Open Folder** and open the extracted `azure-ai` folder (the folder containing `app.py`).
3. Open **Terminal → New Terminal**.
4. Install packages:
   ```bash
   python -m pip install -r requirements.txt
   ```
5. Train the model (internet is needed the first time because the Titanic dataset is downloaded through seaborn):
   ```bash
   python train_model.py
   ```
   Confirm that it prints `Model fitted: True` and `Training complete`.
6. Start the app:
   ```bash
   python -m streamlit run app.py
   ```

The training script creates `titanic_model.pkl` and `model_features.pkl` in this same folder. Do not rename these files. The `.pkl` extension is intentional and is used consistently by both Python files.

If you already have old model files, running `python train_model.py` overwrites them with a newly trained model.
