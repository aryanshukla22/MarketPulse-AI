import numpy as np


def calculate_risk_metrics(df):
    df = df.copy()
    returns = df["Daily_Return"].dropna()

    annual_volatility = returns.std() * np.sqrt(252)
    annual_return = returns.mean() * 252

    if annual_volatility != 0:
        sharpe_ratio = annual_return / annual_volatility
    else:
        sharpe_ratio = 0

    cumulative_returns = (1 + returns).cumprod()
    running_max = cumulative_returns.cummax()
    drawdown = (cumulative_returns - running_max) / running_max
    max_drawdown = drawdown.min()

    value_at_risk_95 = np.percentile(returns, 5)

    latest_rsi = df["RSI"].iloc[-1]

    volatility_score = min(annual_volatility * 100, 40)
    drawdown_score = min(abs(max_drawdown) * 100, 30)
    var_score = min(abs(value_at_risk_95) * 1000, 20)

    if latest_rsi > 70 or latest_rsi < 30:
        rsi_risk_score = 10
    elif latest_rsi > 65 or latest_rsi < 35:
        rsi_risk_score = 5
    else:
        rsi_risk_score = 0

    risk_score = volatility_score + drawdown_score + var_score + rsi_risk_score
    risk_score = min(max(risk_score, 0), 100)

    if risk_score <= 35:
        risk_level = "Low Risk"
    elif risk_score <= 65:
        risk_level = "Medium Risk"
    else:
        risk_level = "High Risk"

    return {
        "annual_volatility": annual_volatility,
        "annual_return": annual_return,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": max_drawdown,
        "value_at_risk_95": value_at_risk_95,
        "risk_score": risk_score,
        "risk_level": risk_level
    }
