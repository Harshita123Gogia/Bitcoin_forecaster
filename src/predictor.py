import pickle
import numpy as np

def make_prediction(current_price):
    with open('models/btc_model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    prediction = model.predict(np.array([[current_price]]))
    return prediction[0]