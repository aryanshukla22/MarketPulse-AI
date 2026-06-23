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
from sentiment import get_news_sentiment

st.set_page_config(
    page_title="MarketPulse AI",
    page_icon="📈",
    layout="wide"
)

# Sidebar
st.sidebar.title("MarketPulse AI")
st.sidebar.write("Stock Market Intelligence Dashboard")

stock_options = {
    "Reliance Industries": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "Infosys": "INFY.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "Apple": "AAPL",
    "Microsoft": "MSFT",
    "Tesla": "TSLA",
    "NVIDIA": "NVDA"
}

selected_stock = st.sidebar.selectbox(
    "Select Stock",
    list(stock_options.keys())
)

custom_ticker = st.sidebar.text_input(
    "Or enter custom ticker",
    stock_options[selected_stock]
)

period = st.sidebar.selectbox(
    "Select Time Period",
    ["6mo", "1y", "2y", "5y"],
    index=2
)

run_analysis = st.sidebar.button("Run Analysis")

ticker = custom_ticker.strip().upper()

# Main Title
st.title("📈 MarketPulse AI")
st.subheader("End-to-End Stock Market Intelligence Dashboard")

st.write(
    "This dashboard combines stock price analysis, technical indicators, "
    "machine learning forecasting, risk analytics, and intelligence scoring."
)

if run_analysis or True:
    try:
        df = fetch_stock_data(ticker=ticker, period=period)
        df = add_technical_indicators(df)

        forecast_results = train_xgboost_model(df)
        risk_results = calculate_risk_metrics(df)
        sentiment_results = get_news_sentiment(ticker)

        intelligence_results = calculate_intelligence_score(
            df,
            forecast_results,
            risk_results,
            sentiment_results
        )

        st.success(f"Data loaded successfully for {ticker}")

        # Top Summary Cards
        st.subheader("Market Summary")

        col1, col2, col3, col4 = st.columns(4)

        latest_close = df["Close"].iloc[-1]
        latest_rsi = df["RSI"].iloc[-1]
        latest_volatility = df["Volatility"].iloc[-1]
        latest_return = df["Daily_Return"].iloc[-1]

        col1.metric("Latest Close Price", round(latest_close, 2))
        col2.metric("Daily Return", f"{round(latest_return * 100, 2)}%")
        col3.metric("RSI", round(latest_rsi, 2))
        col4.metric("Volatility", round(latest_volatility, 4))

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
            "Risk Level",
            risk_results["risk_level"]
        )

        col8.metric(
            "Intelligence Score",
            round(intelligence_results["intelligence_score"], 2)
        )

        # Tabs
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
            [
                "Technical Analysis",
                "ML Forecasting",
                "Risk Analytics",
                "News Sentiment",
                "Intelligence Score",
                "Data Preview"
            ]
        )

        with tab1:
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

        with tab2:
            st.subheader("Machine Learning Forecasting - XGBoost")

            f_col1, f_col2, f_col3, f_col4 = st.columns(4)

            f_col1.metric(
                "Next Day Predicted Close",
                round(forecast_results["next_day_prediction"], 2)
            )

            f_col2.metric(
                "Prediction Signal",
                forecast_results["signal"]
            )

            f_col3.metric(
                "RMSE",
                round(forecast_results["rmse"], 2)
            )

            f_col4.metric(
                "Directional Accuracy",
                f"{round(forecast_results['directional_accuracy'], 2)}%"
            )

            performance_data = {
                "Metric": ["RMSE", "MAE", "R² Score", "Directional Accuracy"],
                "Value": [
                    str(round(forecast_results["rmse"], 2)),
                    str(round(forecast_results["mae"], 2)),
                    str(round(forecast_results["r2"], 4)),
                    f"{round(forecast_results['directional_accuracy'], 2)}%"
                ]
            }

            st.table(performance_data)

            st.subheader("Actual vs Predicted Closing Price")

            prediction_df = forecast_results["y_test"].to_frame(name="Actual_Close")
            prediction_df["Predicted_Close"] = forecast_results["y_pred"]
            prediction_df.index = df.loc[prediction_df.index, "Date"].values

            st.line_chart(prediction_df)

        with tab3:
            st.subheader("Risk Analytics")

            r_col1, r_col2, r_col3, r_col4 = st.columns(4)

            r_col1.metric("Risk Score", round(risk_results["risk_score"], 2))
            r_col2.metric("Risk Level", risk_results["risk_level"])
            r_col3.metric("Sharpe Ratio", round(risk_results["sharpe_ratio"], 2))
            r_col4.metric(
                "Max Drawdown",
                f"{round(risk_results['max_drawdown'] * 100, 2)}%"
            )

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
        with tab4:
            st.subheader("News Sentiment Analysis")

            s_col1, s_col2, s_col3, s_col4 = st.columns(4)

            s_col1.metric(
                "Average Sentiment",
                round(sentiment_results["average_sentiment"], 4)
            )

            s_col2.metric(
                "Overall Sentiment",
                sentiment_results["sentiment_label"]
            )

            s_col3.metric(
                "Positive News",
                sentiment_results["positive_count"]
            )

            s_col4.metric(
                "Negative News",
                sentiment_results["negative_count"]
            )

            if sentiment_results["news_data"]:
                st.write("Latest News Headlines")
                st.dataframe(sentiment_results["news_data"])
            else:
                st.warning("No latest news found for this ticker.")

        with tab5:
            st.subheader("Stock Intelligence Score")

            i_col1, i_col2, i_col3, i_col4 = st.columns(4)

            i_col1.metric(
                "Final Intelligence Score",
                round(intelligence_results["intelligence_score"], 2)
            )

            i_col2.metric(
                "Signal Label",
                intelligence_results["intelligence_label"]
            )

            i_col3.metric(
                "Technical Score",
                round(intelligence_results["technical_score"], 2)
            )

            i_col4.metric(
                "Forecast Score",
                round(intelligence_results["forecast_score"], 2)
            )

            score_data = {
                "Component": [
                    "Technical Score",
                    "Forecast Score",
                    "Risk Component",
                    "Sentiment Score",
                    "Final Intelligence Score",
                    "Signal Label"
                ],
                "Value": [
                    str(round(intelligence_results["technical_score"], 2)),
                    str(round(intelligence_results["forecast_score"], 2)),
                    str(round(intelligence_results["risk_component"], 2)),
                    str(round(intelligence_results["Sentiment_score"], 2)),
                    str(round(intelligence_results["intelligence_score"], 2)),
                    intelligence_results["intelligence_label"]
                ]
            }

            st.table(score_data)

            st.info(
                "The intelligence score is calculated using technical trend strength, "
                "forecasting performance, and risk-adjusted analysis."
            )

        with tab6:
            st.subheader("Processed Stock Data")
            st.dataframe(df.tail(20))

        st.warning(
            "Disclaimer: This dashboard provides data-driven decision-support insights only. "
            "It should not be treated as direct financial advice."
        )

    except Exception as e:
        st.error(f"Error: {e}")
