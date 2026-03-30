import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pickle # Used to save the model to a file
import os

def train_model(df):
    """
    Trains a Linear Regression model using 'Close' price 
    to predict the 'Target' (next day's price).
    """
    # 1. Define Features (X) and Target (y)
    X = df[['Close']].values
    y = df['Target'].values
    
    # 2. Split data: 80% for training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 3. Initialize and train the model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # 4. Create the models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)
    
    # 5. Save the trained model to the /models folder
    model_file_path = 'models/btc_predictor.pkl'
    with open(model_file_path, 'wb') as f:
        pickle.dump(model, f)
        
    # 6. Calculate accuracy score
    score = model.score(X_test, y_test)
    print(f"✅ Model trained! Test Accuracy (R^2): {score:.4f}")
    print(f"✅ Saved model to: {model_file_path}")
    
    return model