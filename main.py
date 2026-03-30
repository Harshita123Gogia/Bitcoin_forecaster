import os
import pandas as pd
from src.data_loader import download_btc_data, prepare_features
from src.trainer import train_model
from src.model_manager import load_model

def run_forecaster():
    print("--- Bitcoin Price Forecaster Starting ---")
    
    # 1. Ensure directories exist
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)

    # 2. Fetch and Prepare Data
    # Downloads data and saves to data/raw_btc.csv
    raw_df = download_btc_data(ticker="BTC-USD", period="1y") 
    processed_df = prepare_features(raw_df)
    
    # 3. Train the Model
    # This will save btc_predictor.pkl in the models/ folder
    model = train_model(processed_df)
    
    # 4. Make a Prediction for Tomorrow
    # Get the most recent closing price
    latest_price = raw_df['Close'].iloc[-1].values[0] 
    
    # Load the model we just saved to ensure it works
    trained_model = load_model()
    
    # Predict the next price
    prediction = trained_model.predict([[latest_price]])
    
    # 5. Display Results
    print("\n" + "="*30)
    print(f"Current Date: 2026-03-30")
    print(f"Latest Market Price: ${latest_price:,.2f}")
    print(f"Predicted Price for Tomorrow: ${prediction[0]:,.2f}")
    print("="*30)

if __name__ == "__main__":
    try:
        run_forecaster()
    except Exception as e:
        print(f"❌ An error occurred: {e}")