import yfinance as yf
import pandas as pd


def fetch_stock_data(ticker="RELIANCE.NS", period="2y", interval="1d"):
    df = yf.download(
        ticker,
        period=period,
        interval=interval,
        progress=False,
        auto_adjust=False
    )

    if df.empty:
        raise ValueError(f"No data found for ticker: {ticker}")

    # Fix multi-index columns if yfinance returns them
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    df.reset_index(inplace=True)

    required_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    df = df[[col for col in required_cols if col in df.columns]]

    return df


if __name__ == "__main__":
    data = fetch_stock_data("RELIANCE.NS")
    print(data.head())
    print(data.tail())

