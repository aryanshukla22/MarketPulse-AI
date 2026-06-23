def calculate_intelligence_score(df, forecast_results, risk_results):
    latest = df.iloc[-1]

    technical_score = 0

    if latest["Close"] > latest["SMA_20"]:
        technical_score += 20

    if latest["Close"] > latest["SMA_50"]:
        technical_score += 20

    if 40 <= latest["RSI"] <= 60:
        technical_score += 20
    elif 30 <= latest["RSI"] < 70:
        technical_score += 12
    else:
        technical_score += 5

    if latest["MACD"] > latest["MACD_Signal"]:
        technical_score += 20

    if latest["Daily_Return"] > 0:
        technical_score += 10

    median_volatility = df["Volatility"].median()

    if latest["Volatility"] <= median_volatility:
        technical_score += 10
    else:
        technical_score += 5

    technical_score = min(technical_score, 100)

    forecast_score = forecast_results["directional_accuracy"]

    if forecast_results["signal"] == "UP":
        forecast_score += 5

    forecast_score = min(forecast_score, 100)

    risk_component = 100 - risk_results["risk_score"]

    intelligence_score = (
        0.40 * technical_score
        + 0.35 * forecast_score
        + 0.25 * risk_component
    )

    if intelligence_score >= 75:
        intelligence_label = "Strong Positive"
    elif intelligence_score >= 60:
        intelligence_label = "Positive / Watch"
    elif intelligence_score >= 45:
        intelligence_label = "Neutral"
    else:
        intelligence_label = "Weak / High Risk"

    return {
        "technical_score": technical_score,
        "forecast_score": forecast_score,
        "risk_component": risk_component,
        "intelligence_score": intelligence_score,
        "intelligence_label": intelligence_label
    }
