import pickle
import os
from sklearn.linear_model import LinearRegression

MODEL_PATH = "models/btc_predictor.pkl"

def save_model(model):
    """Saves the trained model to the models/ directory."""
    os.makedirs('models', exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model successfully saved to {MODEL_PATH}")

def load_model():
    """Loads the model from disk."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("No trained model found. Run trainer first!")
        
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)