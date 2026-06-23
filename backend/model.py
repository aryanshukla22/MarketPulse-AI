import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def train_xgboost_model(df):
    df = df.copy()

    # Target: next day's closing price
    df["Next_Close"] = df["Close"].shift(-1)

    feature_cols = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "SMA_20",
        "SMA_50",
        "RSI",
        "MACD",
        "MACD_Signal",
        "Daily_Return",
        "Volatility"
    ]

    df = df.dropna()

    X = df[feature_cols]
    y = df["Next_Close"]

    # Time-based split, not random split
    split_index = int(len(df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Directional Accuracy
    actual_direction = np.sign(y_test.values - X_test["Close"].values)
    predicted_direction = np.sign(y_pred - X_test["Close"].values)
    directional_accuracy = np.mean(actual_direction == predicted_direction) * 100

    # Predict next day using latest row
    latest_features = X.iloc[[-1]]
    next_day_prediction = model.predict(latest_features)[0]

    latest_close = df["Close"].iloc[-1]

    if next_day_prediction > latest_close:
        signal = "UP"
    elif next_day_prediction < latest_close:
        signal = "DOWN"
    else:
        signal = "NEUTRAL"

    results = {
        "model": model,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "directional_accuracy": directional_accuracy,
        "latest_close": latest_close,
        "next_day_prediction": next_day_prediction,
        "signal": signal,
        "y_test": y_test,
        "y_pred": y_pred
    }

    return results
