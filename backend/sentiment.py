import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


def get_news_sentiment(ticker, max_news=10):
    analyzer = SentimentIntensityAnalyzer()

    try:
        stock = yf.Ticker(ticker)
        news_items = stock.news
    except Exception:
        news_items = []

    if not news_items:
        return {
            "average_sentiment": 0,
            "sentiment_label": "Neutral",
            "positive_count": 0,
            "negative_count": 0,
            "neutral_count": 0,
            "news_data": []
        }

    news_data = []
    scores = []

    for item in news_items[:max_news]:
        title = item.get("title", "")

        # Some yfinance versions store title inside content
        if not title and "content" in item:
            title = item["content"].get("title", "")

        if not title:
            continue

        sentiment_score = analyzer.polarity_scores(title)["compound"]
        scores.append(sentiment_score)

        if sentiment_score >= 0.05:
            label = "Positive"
        elif sentiment_score <= -0.05:
            label = "Negative"
        else:
            label = "Neutral"

        publisher = item.get("publisher", "Unknown")
        link = item.get("link", "")

        if "content" in item:
            publisher = item["content"].get("provider", {}).get("displayName", publisher)
            link = item["content"].get("canonicalUrl", {}).get("url", link)

        news_data.append(
            {
                "Headline": title,
                "Publisher": publisher,
                "Sentiment Score": round(sentiment_score, 4),
                "Sentiment": label,
                "Link": link
            }
        )

    if not scores:
        average_sentiment = 0
    else:
        average_sentiment = sum(scores) / len(scores)

    positive_count = sum(1 for item in news_data if item["Sentiment"] == "Positive")
    negative_count = sum(1 for item in news_data if item["Sentiment"] == "Negative")
    neutral_count = sum(1 for item in news_data if item["Sentiment"] == "Neutral")

    if average_sentiment >= 0.05:
        sentiment_label = "Positive"
    elif average_sentiment <= -0.05:
        sentiment_label = "Negative"
    else:
        sentiment_label = "Neutral"

    return {
        "average_sentiment": average_sentiment,
        "sentiment_label": sentiment_label,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "neutral_count": neutral_count,
        "news_data": news_data
    }
