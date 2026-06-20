# 📈 Stock Price Predictor App

A deep learning-based stock price forecasting web application built with LSTM neural networks and Streamlit.

## 🚀 Live Demo
> Coming soon — deploying on Streamlit Cloud

## 📌 What It Does
- Fetches **live stock data** automatically from Yahoo Finance
- Displays **historical price trends** with interactive charts
- Calculates **100, 200, and 250-day Moving Averages**
- Predicts **next 7 business days** of closing prices using an LSTM model
- Supports **any stock symbol** — US stocks, crypto, and Indian stocks

## 🖼️ Screenshots
> Add screenshots of your app here after deployment

## 🛠️ Tech Stack
| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Keras / TensorFlow | LSTM deep learning model |
| Streamlit | Interactive web dashboard |
| Yahoo Finance (yfinance) | Live stock data retrieval |
| Scikit-learn | Data preprocessing (MinMaxScaler) |
| Matplotlib | Data visualization |
| Pandas / NumPy | Data manipulation |

## 📂 Project Structure
```
stock-price-prediction/
│
├── web_stock_price_predictor.py   # Main Streamlit app
├── Latest_stock_price_model.keras # Trained LSTM model
├── Weekly_stock_price_model.keras # Weekly prediction model
├── stock_price.ipynb              # Model training notebook
└── README.md                      # Project documentation
```

## ⚙️ How to Run Locally

**1. Clone the repository**
```bash
git clone https://github.com/SathwikBoddula/stock-price-prediction.git
cd stock-price-prediction
```

**2. Install dependencies**
```bash
pip install streamlit keras tensorflow yfinance scikit-learn matplotlib pandas numpy
```

**3. Run the app**
```bash
streamlit run web_stock_price_predictor.py
```

**4. Open in browser**
```
http://localhost:8501
```

## 📊 How to Use
1. Enter any stock symbol in the input box
   - US Stocks: `AAPL`, `TSLA`, `GOOGL`
   - Crypto: `BTC-USD`, `ETH-USD`
   - Indian Stocks: `RELIANCE.NS`, `INFY.NS`
2. App automatically fetches the latest 20 years of data
3. Explore tabs for historical data, moving averages, and forecasts

## 🧠 Model Details
- **Architecture:** LSTM (Long Short-Term Memory) Neural Network
- **Training Data:** Historical stock closing prices
- **Input:** Last 100 days of closing prices
- **Output:** Next 7 business days price forecast
- **Preprocessing:** MinMaxScaler normalization (0-1 range)

## 🔮 Future Improvements
- [ ] Retrain model dynamically for each stock
- [ ] Add RSI and MACD technical indicators
- [ ] Deploy live on Streamlit Cloud
- [ ] Add sentiment analysis from financial news
- [ ] Email alerts for price predictions

## 👨‍💻 Author
**Sathwik Boddula**  
B.Tech Computer Science Engineering (AI & ML)  
CMR Technical Campus, Hyderabad  
📧 sathwikboddula05@gmail.com  
🔗 [GitHub](https://github.com/SathwikBoddula)
