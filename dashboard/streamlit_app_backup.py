
import sys
from pathlib import Path

import streamlit as st
import matplotlib.pyplot as plt

# Add backend folder to Python path
ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
sys.path.append(str(BACKEND_DIR))

from data_fetcher import fetch_stock_data
from indicators import add_technical_indicators
from model import train_xgboost_model
from risk_score import calculate_risk_metrics
from intelligence_score import calculate_intelligence_score

st.set_page_config(
    page_title="MarketPulse AI",
    layout="wide"
)

st.title("MarketPulse AI")
st.subheader("End-to-End Stock Market Intelligence Dashboard")

ticker = st.text_input("Enter Stock Ticker", "RELIANCE.NS")

period = st.selectbox(
    "Select Time Period",
    ["6mo", "1y", "2y", "5y"],
    index=2
)

try:
    df = fetch_stock_data(ticker=ticker, period=period)
    df = add_technical_indicators(df)

    st.success(f"Data loaded successfully for {ticker}")

    col1, col2, col3, col4 = st.columns(4)

    latest_close = df["Close"].iloc[-1]
    latest_rsi = df["RSI"].iloc[-1]
    latest_volatility = df["Volatility"].iloc[-1]
    latest_return = df["Daily_Return"].iloc[-1]

    col1.metric("Latest Close Price", round(latest_close, 2))
    col2.metric("RSI", round(latest_rsi, 2))
    col3.metric("Volatility", round(latest_volatility, 4))
    col4.metric("Daily Return", f"{round(latest_return * 100, 2)}%")

    st.subheader("Stock Data Preview")
    st.dataframe(df.tail(10))

    st.subheader("Closing Price with Moving Averages")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["Date"], df["Close"], label="Close Price")
    ax.plot(df["Date"], df["SMA_20"], label="SMA 20")
    ax.plot(df["Date"], df["SMA_50"], label="SMA 50")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    st.pyplot(fig)

    st.subheader("RSI Indicator")
    st.line_chart(df.set_index("Date")["RSI"])

    st.subheader("MACD Indicator")
    st.line_chart(df.set_index("Date")[["MACD", "MACD_Signal"]])

    st.subheader("Volatility")
    st.line_chart(df.set_index("Date")["Volatility"])
    st.subheader("Machine Learning Forecasting - XGBoost")

    forecast_results = train_xgboost_model(df)

    col5, col6, col7, col8 = st.columns(4)

    col5.metric(
        "Next Day Predicted Close",
        round(forecast_results["next_day_prediction"], 2)
    )

    col6.metric(
        "Prediction Signal",
        forecast_results["signal"]
    )

    col7.metric(
        "RMSE",
        round(forecast_results["rmse"], 2)
    )

    col8.metric(
        "Directional Accuracy",
        f"{round(forecast_results['directional_accuracy'], 2)}%"
    )

    st.write("Model Performance")

    performance_data = {
        "Metric": ["RMSE", "MAE", "R² Score", "Directional Accuracy"],
        "Value": [
            round(forecast_results["rmse"], 2),
            round(forecast_results["mae"], 2),
            round(forecast_results["r2"], 4),
            f"{round(forecast_results['directional_accuracy'], 2)}%"
        ]
    }

    st.dataframe(performance_data)

    st.subheader("Actual vs Predicted Closing Price")

    prediction_df = forecast_results["y_test"].to_frame(name="Actual_Close")
    prediction_df["Predicted_Close"] = forecast_results["y_pred"]

    # Use real dates instead of index numbers
    prediction_df.index = df.loc[prediction_df.index, "Date"].values

    st.line_chart(prediction_df)

    st.subheader("Risk Analytics")

    risk_results = calculate_risk_metrics(df)

    risk_col1, risk_col2, risk_col3, risk_col4 = st.columns(4)

    risk_col1.metric("Risk Score", round(risk_results["risk_score"], 2))
    risk_col2.metric("Risk Level", risk_results["risk_level"])
    risk_col3.metric("Sharpe Ratio", round(risk_results["sharpe_ratio"], 2))
    risk_col4.metric("Max Drawdown", f"{round(risk_results['max_drawdown'] * 100, 2)}%")

    risk_data = {
        "Metric": [
            "Annual Volatility",
            "Annual Return",
            "Sharpe Ratio",
            "Max Drawdown",
            "Value at Risk 95%",
            "Risk Score",
            "Risk Level"
        ],
        "Value": [
            f"{round(risk_results['annual_volatility'] * 100, 2)}%",
            f"{round(risk_results['annual_return'] * 100, 2)}%",
            str(round(risk_results["sharpe_ratio"], 2)),
            f"{round(risk_results['max_drawdown'] * 100, 2)}%",
            f"{round(risk_results['value_at_risk_95'] * 100, 2)}%",
            str(round(risk_results["risk_score"], 2)),
            risk_results["risk_level"]
        ]
    }

    st.table(risk_data)

    st.subheader("Stock Intelligence Score")

    intelligence_results = calculate_intelligence_score(
        df,
        forecast_results,
        risk_results
    )

    intel_col1, intel_col2, intel_col3, intel_col4 = st.columns(4)

    intel_col1.metric(
        "Intelligence Score",
        round(intelligence_results["intelligence_score"], 2)
    )

    intel_col2.metric(
        "Signal Label",
        intelligence_results["intelligence_label"]
    )

    intel_col3.metric(
        "Technical Score",
        round(intelligence_results["technical_score"], 2)
    )

    intel_col4.metric(
        "Forecast Score",
        round(intelligence_results["forecast_score"], 2)
    )

    st.info(
        "Disclaimer: This dashboard provides data-driven decision-support insights only. "
        "It should not be treated as direct financial advice."
    )
except Exception as e:
    st.error(f"Error: {e}")
