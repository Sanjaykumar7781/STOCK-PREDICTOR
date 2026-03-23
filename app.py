import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from streamlit_autorefresh import st_autorefresh
from tensorflow.keras.models import load_model

MODEL_PATH = "stock_model.h5"
MIN_HISTORY_DAYS = 60
DATA_CACHE_TTL_SECONDS = 300
DEFAULT_FORECAST_DAYS = 5
MAX_FORECAST_DAYS = 10
BACKTEST_DAYS = 15
YF_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".yfinance_cache")

os.makedirs(YF_CACHE_DIR, exist_ok=True)

try:
    yf.set_tz_cache_location(YF_CACHE_DIR)
except Exception:
    pass

st.set_page_config(page_title="Stock Predictor", layout="wide")
st_autorefresh(interval=60000, key="refresh")

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(120deg, #f6f8ff 0%, #f8fff9 45%, #fffaf2 100%);
    }
    .title-wrap {
        padding: 1.0rem 1.2rem;
        border-radius: 14px;
        background: rgba(255, 255, 255, 0.75);
        border: 1px solid rgba(40, 60, 90, 0.08);
        box-shadow: 0 8px 22px rgba(31, 61, 90, 0.08);
        margin-bottom: 0.8rem;
    }
    .subtitle {
        color: #3d4f65;
        margin-top: -0.2rem;
        margin-bottom: 0;
        font-size: 0.96rem;
    }
    .card {
        background: rgba(255, 255, 255, 0.82);
        border: 1px solid rgba(24, 46, 73, 0.08);
        border-radius: 14px;
        padding: 0.9rem 1rem;
        box-shadow: 0 8px 18px rgba(23, 54, 88, 0.06);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_trained_model():
    return load_model(MODEL_PATH)


@st.cache_data(ttl=DATA_CACHE_TTL_SECONDS)
def load_stock_data(stock):
    try:
        data = yf.download(
            stock,
            period='2y',
            progress=False,
            auto_adjust=False,
            threads=False,
        )
    except Exception:
        return pd.DataFrame()

    if data is None or data.empty:
        return pd.DataFrame()

    return data


def extract_close_frame(data):
    if data is None or data.empty:
        return pd.DataFrame()

    if isinstance(data.columns, pd.MultiIndex):
        close_column = None
        for column in data.columns:
            if column[0] == "Close" or column[-1] == "Close":
                close_column = column
                break
        if close_column is None:
            return pd.DataFrame()
        close_df = data.loc[:, [close_column]].copy()
    else:
        if "Close" not in data.columns:
            return pd.DataFrame()
        close_df = data[["Close"]].copy()

    close_df.columns = ["Close"]
    close_df = close_df.dropna()
    return close_df


def predict_today_from_history(close_df, model):
    if len(close_df) < MIN_HISTORY_DAYS + 1:
        return None

    history_df = close_df.iloc[:-1].copy()
    scaler = MinMaxScaler()
    scaled_history = scaler.fit_transform(history_df)
    x_input = scaled_history[-MIN_HISTORY_DAYS:].reshape(1, MIN_HISTORY_DAYS, 1)
    predicted_scaled = model.predict(x_input, verbose=0)
    return float(scaler.inverse_transform(predicted_scaled)[0][0])


def predict_future_prices(close_df, model, forecast_days):
    if close_df.empty or len(close_df) < MIN_HISTORY_DAYS:
        return []

    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(close_df)
    rolling = scaled_data[-MIN_HISTORY_DAYS:].reshape(-1).tolist()

    preds = []
    for _ in range(forecast_days):
        x_input = np.array(rolling[-MIN_HISTORY_DAYS:]).reshape(1, MIN_HISTORY_DAYS, 1)
        pred_scaled = model.predict(x_input, verbose=0)
        pred_value = float(scaler.inverse_transform(pred_scaled)[0][0])
        preds.append(pred_value)
        rolling.append(float(pred_scaled[0][0]))

    return preds


def business_dates_after(last_date, periods):
    start = pd.to_datetime(last_date) + pd.Timedelta(days=1)
    return pd.bdate_range(start=start, periods=periods)


def backtest_recent_days(close_df, model, test_days=BACKTEST_DAYS):
    if len(close_df) < MIN_HISTORY_DAYS + test_days:
        return pd.DataFrame(), None, None

    rows = []
    for offset in range(test_days, 0, -1):
        idx = len(close_df) - offset
        history_df = close_df.iloc[:idx].copy()
        actual = float(close_df.iloc[idx]["Close"])

        if len(history_df) < MIN_HISTORY_DAYS:
            continue

        scaler = MinMaxScaler()
        scaled_history = scaler.fit_transform(history_df)
        x_input = scaled_history[-MIN_HISTORY_DAYS:].reshape(1, MIN_HISTORY_DAYS, 1)
        pred_scaled = model.predict(x_input, verbose=0)
        predicted = float(scaler.inverse_transform(pred_scaled)[0][0])

        rows.append(
            {
                "Date": pd.to_datetime(close_df.index[idx]).date(),
                "Actual": round(actual, 2),
                "Predicted": round(predicted, 2),
                "Abs Error": round(abs(actual - predicted), 2),
            }
        )

    if not rows:
        return pd.DataFrame(), None, None

    result_df = pd.DataFrame(rows)
    mae = float(result_df["Abs Error"].mean())
    mape = float(
        (abs((result_df["Actual"] - result_df["Predicted"]) / result_df["Actual"]).replace([np.inf, -np.inf], np.nan).dropna().mean())
        * 100
    )
    return result_df, mae, mape


try:
    model = load_trained_model()
except Exception as exc:
    st.error(f"Could not load model '{MODEL_PATH}'. Details: {exc}")
    st.stop()

st.markdown(
    """
    <div class="title-wrap">
        <h2 style="margin:0; color:#1e324a;">Stock Forecast Dashboard</h2>
        <p class="subtitle">Live close + model-based forecast for upcoming trading days.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

stocks = [
    'AAPL', 'TSLA', 'GOOGL', 'MSFT', 'AMZN',
    'META', 'NFLX', 'NVDA', 'AMD', 'INTC',
    'RELIANCE.NS', 'TCS.NS', 'INFY.NS',
    'HDFCBANK.NS', 'ICICIBANK.NS', 'SBIN.NS',
    'WIPRO.NS', 'ITC.NS', 'LT.NS', 'AXISBANK.NS',
]

ctrl1, ctrl2 = st.columns([2, 1])
with ctrl1:
    selected_stock = st.selectbox("Select Stock", stocks)
with ctrl2:
    forecast_days = st.slider(
        "Forecast Days",
        min_value=1,
        max_value=MAX_FORECAST_DAYS,
        value=DEFAULT_FORECAST_DAYS,
        step=1,
    )

raw_df = load_stock_data(selected_stock)
close_df = extract_close_frame(raw_df)

if close_df.empty or "Close" not in close_df.columns or len(close_df) < MIN_HISTORY_DAYS:
    st.error(f"Not enough valid data for {selected_stock}. Please retry after data is available.")
else:
    live_price = float(close_df['Close'].iloc[-1])
    last_date = pd.to_datetime(close_df.index[-1])

    pred_today = predict_today_from_history(close_df, model)
    future_prices = predict_future_prices(close_df, model, forecast_days)
    future_dates = business_dates_after(last_date, forecast_days)

    if not future_prices:
        st.error("Prediction failed. Please try again.")
    else:
        next_day_price = future_prices[0]
        signal = "BUY" if next_day_price > live_price else "SELL"

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Today Close", f"{live_price:.2f}")
        k2.metric("Predicted Next Day", f"{next_day_price:.2f}", delta=f"{next_day_price - live_price:.2f}")
        k3.metric("Model Signal", signal)
        if pred_today is None:
            k4.metric("Predicted Today", "N/A")
        else:
            k4.metric("Predicted Today", f"{pred_today:.2f}", delta=f"{pred_today - live_price:.2f}")

        hist_window = close_df.tail(120)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=hist_window.index,
                y=hist_window['Close'],
                name='Historical Close',
                mode='lines',
                line=dict(color='#2b6cb0', width=2.5),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[last_date] + list(future_dates),
                y=[live_price] + future_prices,
                name='Forecast',
                mode='lines+markers',
                line=dict(color='#ed8936', width=2.8, dash='dash'),
                marker=dict(size=7),
            )
        )

        fig.update_layout(
            height=480,
            margin=dict(l=10, r=10, t=35, b=10),
            title=f"{selected_stock} | Today + Next {forecast_days} Trading Days",
            plot_bgcolor='rgba(255,255,255,0.65)',
            paper_bgcolor='rgba(255,255,255,0.0)',
            hovermode='x unified',
        )
        st.plotly_chart(fig, use_container_width=True)

        forecast_table = pd.DataFrame(
            {
                "Date": [d.date() for d in future_dates],
                "Predicted Close": [round(v, 2) for v in future_prices],
            }
        )

        left, right = st.columns([1.2, 1])
        with left:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader("Upcoming Forecast")
            st.dataframe(forecast_table, use_container_width=True, hide_index=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with right:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.subheader("Summary")
            projected_change = ((future_prices[-1] - live_price) / live_price) * 100
            st.write(f"Last close date: **{last_date.date()}**")
            st.write(f"Projected {forecast_days}-day change: **{projected_change:.2f}%**")
            st.write(f"Expected direction: **{signal}**")
            st.markdown('</div>', unsafe_allow_html=True)

        backtest_df, mae, mape = backtest_recent_days(close_df, model, BACKTEST_DAYS)
        with st.expander("Model Validation (Recent Backtest)", expanded=False):
            if backtest_df.empty:
                st.info("Not enough history for backtest metrics yet.")
            else:
                c1, c2 = st.columns(2)
                c1.metric("Backtest MAE", f"{mae:.2f}")
                c2.metric("Backtest MAPE", f"{mape:.2f}%")
                if mape is not None and mape > 5:
                    st.warning("Model error is high on recent days, so future forecasts may be less reliable.")
                st.dataframe(backtest_df, use_container_width=True, hide_index=True)
