import yfinance as yf
import pandas as pd
import os

def download_btc_data(ticker="BTC-USD", period="max"):
    """Downloads historical data and saves to data/raw_btc.csv"""
    print(f"Downloading {ticker} data...")
    df = yf.download(ticker, period=period)
    
    # Ensure directory exists
    os.makedirs('data', exist_ok=True)
    df.to_csv("data/raw_btc.csv")
    return df

def prepare_features(df):
    """Cleans data and adds basic features for the model."""
    df = df[['Close']].copy()
    
    # Feature Engineering: Add 7-day Moving Average
    df['MA7'] = df['Close'].rolling(window=7).mean()
    
    # The 'Target' is the next day's Close price
    df['Target'] = df['Close'].shift(-1)
    
    # Drop rows with NaN (caused by shifting/rolling)
    df.dropna(inplace=True)
    return df