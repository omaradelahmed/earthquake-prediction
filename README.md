# Earthquake Prediction using Deep Learning

This project predicts earthquake characteristics (Depth and Magnitude) based on location and time features.

## 📂 Project Structure
```
earthquake-prediction/
├── notebooks/
│   └── earthquake_predictions.ipynb   # Jupyter Notebook with full workflow
├── src/
│   ├── data_preprocessing.py          # Data loading & preprocessing
│   ├── train_model.py                 # Model training script
│   └── evaluate_model.py              # Evaluation & visualization
├── models/
│   ├── earthquake_model.keras         # Saved trained model
│   └── scaler.pkl                     # StandardScaler object
├── data/
│   └── dataset.csv                    # Dataset (optional if large)
├── requirements.txt                   # Required Python libraries
└── .gitignore
```

## 🚀 How to Run
1. Clone the repo:
   ```bash
   git clone https://github.com/<your-username>/earthquake-prediction.git
   cd earthquake-prediction
   ```

2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the notebook:
   ```bash
   jupyter notebook notebooks/earthquake_predictions.ipynb
   ```

4. Or train via script:
   ```bash
   python src/train_model.py
   ```

## 📊 Results
- Model trained with MSE loss
- Training & validation loss plots available in notebook

## 🔮 Future Work
- Add more features (e.g., tectonic plates data, seismic history)
- Try different models (LSTM, GRU, Random Forest)
- Hyperparameter tuning

---

Made with ❤️ by Omar Adel
