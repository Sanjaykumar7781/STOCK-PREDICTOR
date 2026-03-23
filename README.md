# Stock Forecast Dashboard

A Streamlit app that loads market data from Yahoo Finance, runs an LSTM model (`stock_model.h5`), and shows live price + short-term stock forecasts.

## What This Project Shows

- Today close price for the selected stock.
- Predicted next trading day close.
- Predicted value for upcoming N trading days (1-10 days).
- Forecast chart (historical + predicted line).
- Forecast table with date-wise predicted close.
- Basic model validation panel:
  - Recent backtest (actual vs predicted)
  - MAE and MAPE metrics

## Prediction Logic (High Level)

- Model file: `stock_model.h5`
- Model input window: last **60 close prices**.
- Data source: Yahoo Finance (`yfinance`).
- For multi-day forecast, the model predicts day-by-day iteratively (predicted value is fed back for next step).

## Requirements

- Python 3.10+ (3.11/3.12/3.13 should work if dependencies install correctly)
- Internet connection (required for Yahoo Finance data)
- `stock_model.h5` present in project root

Python packages:
- streamlit
- yfinance
- numpy
- pandas
- scikit-learn
- plotly
- tensorflow
- streamlit-autorefresh

## Setup

### 1) Create and activate virtual environment (recommended)

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install streamlit yfinance numpy pandas scikit-learn plotly tensorflow streamlit-autorefresh
```

## Run the App

From project root:

```powershell
streamlit run app.py
```

After command runs, open the local URL shown by Streamlit (usually `http://localhost:8501`).

## Project Files

- `app.py` - Main Streamlit dashboard code
- `stock_model.h5` - Trained forecasting model
- `.yfinance_cache/` - Local cache folder created automatically

## Notes About Forecast Accuracy

- This app is for **educational/research use**, not financial advice.
- Forecast quality depends on how `stock_model.h5` was trained.
- Sudden market events/news can make predictions inaccurate.
- Multi-day forecasts usually have higher error than next-day forecasts.

## Troubleshooting

### Import errors in IDE (lines with yfinance/sklearn/plotly/tensorflow)
Use the same Python interpreter as your `.venv`, then install dependencies again.

### "Not enough valid data"
- Check internet connection.
- Try another stock ticker.
- Refresh after a minute.

### Forecast looks wrong
- Open **Model Validation (Recent Backtest)** in the app.
- If MAPE is high, retrain/update `stock_model.h5`.

## Disclaimer

This tool does not guarantee trading profits. Use predictions carefully and combine with your own analysis/risk management.
