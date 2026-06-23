# MarketPulse AI

## End-to-End Stock Market Intelligence Dashboard Using Machine Learning, Risk Analytics, and News Sentiment Analysis

MarketPulse AI is a data science project that analyzes stock market data using technical indicators, machine learning forecasting, risk analytics, and financial news sentiment analysis. The system provides an interactive Streamlit dashboard where users can select a stock ticker, view historical trends, analyze technical signals, evaluate risk, and generate a stock intelligence score.

## Project Overview

Stock market analysis usually requires checking multiple sources such as price charts, technical indicators, financial news, volatility metrics, and forecasting models. MarketPulse AI combines these components into one unified dashboard to support data-driven decision-making.

The project is designed as a decision-support system and does not provide direct financial advice.

## Key Features

* Historical stock data collection using Yahoo Finance
* Technical indicators including SMA, RSI, MACD, Bollinger Bands, daily returns, and volatility
* Machine learning-based next-day closing price prediction using XGBoost
* Model evaluation using RMSE, MAE, R² Score, and Directional Accuracy
* Risk analytics using volatility, Sharpe Ratio, Maximum Drawdown, and Value at Risk
* News sentiment analysis using VADER sentiment scoring
* Final Stock Intelligence Score combining technical, forecasting, risk, and sentiment components
* Interactive Streamlit dashboard with sidebar, tabs, charts, and summary cards

## Technology Stack

* Python
* Pandas
* NumPy
* yfinance
* Scikit-learn
* XGBoost
* TA Library
* VADER Sentiment
* Matplotlib
* Streamlit

## Project Architecture

```text
Stock Market Data + News Data
        ↓
Data Collection Layer
        ↓
Feature Engineering
        ↓
Technical Indicator Calculation
        ↓
Machine Learning Forecasting
        ↓
Risk Analytics
        ↓
News Sentiment Analysis
        ↓
Stock Intelligence Score
        ↓
Interactive Streamlit Dashboard
```

## Modules

### 1. Data Collection

The system fetches historical stock market data such as open, high, low, close, and volume using the `yfinance` library.

### 2. Technical Analysis

The dashboard calculates and visualizes technical indicators such as:

* Simple Moving Average 20
* Simple Moving Average 50
* Relative Strength Index
* MACD
* Bollinger Bands
* Daily Return
* Volatility

### 3. Machine Learning Forecasting

An XGBoost regression model is trained using technical and price-based features to predict the next-day closing price.

Evaluation metrics include:

* RMSE
* MAE
* R² Score
* Directional Accuracy

### 4. Risk Analytics

The system calculates risk-related metrics such as:

* Annual Volatility
* Annual Return
* Sharpe Ratio
* Maximum Drawdown
* Value at Risk
* Risk Score
* Risk Level

### 5. News Sentiment Analysis

Latest stock-related news headlines are fetched and analyzed using VADER sentiment analysis. Each headline is classified as:

* Positive
* Negative
* Neutral

The average sentiment score is used as one component of the final intelligence score.

### 6. Stock Intelligence Score

The final score combines:

* Technical Score
* Forecast Score
* Risk Component
* Sentiment Score

This score gives a summarized view of the stock’s current condition based on multiple data science components.

## How to Run the Project

### 1. Clone the repository

```bash
git clone <your-repository-link>
cd MarketPulse-AI
```

### 2. Create virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the dashboard

```bash
python -m streamlit run dashboard/streamlit_app.py
```

## Example Stock Tickers

```text
AAPL
MSFT
TSLA
NVDA
RELIANCE.NS
TCS.NS
INFY.NS
ICICIBANK.NS
```

## Disclaimer

This dashboard is created for academic and educational purposes. It provides data-driven decision-support insights only and should not be treated as direct financial advice.

## Author

Aryan Shukla
B.Tech Computer Science and Engineering
Bennett University

