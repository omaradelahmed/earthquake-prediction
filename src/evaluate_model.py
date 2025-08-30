import matplotlib.pyplot as plt
from keras.models import load_model
import pickle

# Load trained model & scaler
model = load_model('models/earthquake_model.keras')
with open('models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Example: plot training history (assumes history is saved separately or rerun training)
def plot_loss(history):
    plt.plot(history.history['loss'], label='Training loss')
    plt.plot(history.history['val_loss'], label='Validation loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()
