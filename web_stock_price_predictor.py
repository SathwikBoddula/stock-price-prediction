import streamlit as st
import pandas as pd
import numpy as np
from keras.models import load_model
import matplotlib.pyplot as plt
import yfinance as yf
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler

# --- Dark Theme Styling ---
st.markdown("""
    <style>
    html, body, .stApp {
        background-color: #121212;
        color: white;
        font-family: 'Segoe UI', sans-serif;
    }

    .block-container {
        max-width: 95% !important;
        padding-left: 2rem;
        padding-right: 2rem;
    }

    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
        color: white;
        font-weight: bold;
    }

    [data-testid="stSidebar"] {
        background-color: #1e1e1e;
    }

    .stButton > button {
        background-color: #00FFFF;
        color: black;
        font-weight: bold;
        padding: 0.5rem 1rem;
        border-radius: 5px;
        border: none;
    }

    .stButton > button:hover {
        background-color: #FFC107;
        transform: translateY(-1px);
    }

    .scroll-table {
        max-height: 400px;
        overflow-y: auto;
        overflow-x: auto;
        background-color: #1e1e1e;
        padding: 10px;
        border-radius: 12px;
        border: 2px solid #00FFFF;
        margin: 0 5px;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: #1f1f1f;
        color: #00FFFF;
        border-radius: 5px;
        padding: 10px;
        font-weight: bold;
    }

    .stTabs [aria-selected="true"] {
        background-color: #00FFFF !important;
        color: black !important;
        box-shadow: 0 0 8px #00FFFF;
    }
    </style>
""", unsafe_allow_html=True)

# --- App Title ---
st.title("📈 Stock Price Predictor App")

# --- Stock Input ---
stock = st.text_input("Enter the Stock ID", "BTC-USD")#deafult

# --- Fetch Historical Data ---
end = datetime.now()
start = datetime(end.year - 20, end.month, end.day)
btc_data = yf.download(stock, start, end)
model = load_model("Latest_stock_price_model.keras")

# --- Preprocessing --- Moving Average
btc_data['MA_250'] = btc_data.Close.rolling(250).mean()
btc_data['MA_200'] = btc_data.Close.rolling(200).mean()
btc_data['MA_100'] = btc_data.Close.rolling(100).mean()
x_test = btc_data[['Close']]

# --- Graph Plotter ---
def plot_graph(figsize, values, full_data, extra_data=0, extra_dataset=None):
    fig = plt.figure(figsize=figsize)
    plt.plot(values, 'royalblue', label='Moving Average')
    plt.plot(full_data.Close, 'cyan', label='Close Price')
    if extra_data:
        plt.plot(extra_dataset, 'green', label='Extra')
    plt.legend()
    plt.title(f"{stock} Trend", color='white')
    fig.patch.set_facecolor('#121212')
    plt.gca().set_facecolor('#1e1e1e')
    plt.tick_params(colors='white')
    return fig

# --- Future Prediction ---
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(x_test[['Close']])
N = 7
last_100_days = scaled_data[-100:].reshape(1, 100, 1)
future_predictions = []

for _ in range(N):
    next_pred = model.predict(last_100_days, verbose=0)[0, 0]
    future_predictions.append(next_pred)
    last_100_days = np.roll(last_100_days, -1, axis=1)
    last_100_days[0, -1, 0] = next_pred

future_predictions = np.array(future_predictions).reshape(-1, N)
inv_future_predictions = scaler.inverse_transform(future_predictions)
future_dates = pd.date_range(start=btc_data.index[-1], periods=N+1, freq='D')[1:]
future_plot_data = pd.DataFrame({f'{stock} Predicted Close Price': inv_future_predictions[0]}, index=future_dates)

# --- TABS ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📄 Stock Data",
    "📊 Moving Averages",
    "📈 Combined Averages",
    "🧮 Prediction Table",
    "📉 Forecast Chart"
])

with tab1:
    st.subheader(f"{stock} Historical Stock Data")
    with st.container():
        st.markdown('<div class="scroll-container">', unsafe_allow_html=True)
        st.dataframe(btc_data.iloc[::-1].reset_index(), use_container_width=True)  # Show all data latest to oldest
        st.markdown('</div>', unsafe_allow_html=True)


with tab2:
    st.subheader("250-Day Moving Average")
    st.pyplot(plot_graph((15, 6), btc_data['MA_250'], btc_data))
    st.subheader("200-Day Moving Average")
    st.pyplot(plot_graph((15, 6), btc_data['MA_200'], btc_data))
    st.subheader("100-Day Moving Average")
    st.pyplot(plot_graph((15, 6), btc_data['MA_100'], btc_data))

with tab3:
    st.subheader("100-Day vs 250-Day Moving Averages")
    st.pyplot(plot_graph((15, 6), btc_data['MA_100'], btc_data, 1, btc_data['MA_250']))

with tab4:
    st.subheader(f"{stock} Predicted Close Prices for Next 7 Days")
    st.dataframe(future_plot_data, use_container_width=True)

with tab5:
    st.subheader(f"{stock} Forecast Chart")
    fig_future = plt.figure(figsize=(15, 6))
    plt.plot(future_plot_data, label=f"{stock} Predicted Prices", color='magenta')
    plt.title(f"{stock} - Future Close Price Forecast", color='white')
    plt.legend()
    fig_future.patch.set_facecolor('#121212')
    plt.gca().set_facecolor('#1e1e1e')
    plt.tick_params(colors='white')
    st.pyplot(fig_future)
