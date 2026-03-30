# 📈 Bitcoin Price Forecaster

A modular Python-based machine learning project that uses historical data to forecast the next day's Bitcoin (BTC) price. This project utilizes Linear Regression to identify trends in market closing prices based on real-time data.

---

## 📂 Project Structure

```text
bitcoin_forecaster/
├── src/
│   ├── __init__.py      # Makes src a Python package
│   ├── data_loader.py    # Fetches BTC data via yfinance API
│   ├── trainer.py       # Trains the Linear Regression model
│   ├── model_manager.py # Handles saving/loading .pkl files
│   └── predictor.py     # Logic for future price forecasting
├── data/                # Stores downloaded CSV datasets
├── models/              # Stores trained .pkl model files
├── main.py              # Entry point to run the entire pipeline
└── requirements.txt     # Project dependencies

🚀 Getting Started
1. Clone the repository
Bash
git clone [https://github.com/Harshita123Gogia/Bitcoin_forecaster.git]
cd bitcoin_forecaster

2. Setup Virtual Environment
Bash
python -m venv venv

# Windows:
.\venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
3. Install Dependencies
Bash
pip install -r requirements.txt

4. Run the Forecast
Bash
python main.py
🛠️ Built With
Python 3.x

yfinance - Real-time financial data downloader

Scikit-Learn - Machine Learning library for Linear Regression

Pandas - Data manipulation and analysis

Pickle - Model serialization

📊 Performance
The model currently achieves an R² score of ~0.97, indicating a strong fit for recent historical price trends.

Disclaimer: Crypto markets are highly volatile. This project is for educational and research purposes only.
"# Bitcoin_forecaster" 
