from pathlib import Path

import pandas as pd
import yfinance as yf


RAW_DIR = Path("data/raw")


def fetch_ticker(
    ticker: str,
    start: str = "2018-01-01",
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch historical OHLCV data and cache the raw CSV."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    cache_file = RAW_DIR / f"{ticker.replace('.', '_')}.csv"

    # Reuse cached data when available
    if use_cache and cache_file.exists():
        print(f"Loading {ticker} from cache...")
        return pd.read_csv(cache_file, parse_dates=["Date"])

    print(f"Downloading {ticker}...")

    df = yf.Ticker(ticker).history(
        start=start,
        auto_adjust=False,
        actions=False,
    )

    if df.empty:
        raise ValueError(f"No data received for {ticker}")

    df = df.reset_index()

    # Keep the columns required by our database
    df = df.rename(columns={
        "Datetime": "Date",
        "Adj Close": "adj_close",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    })

    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime(
        "%Y-%m-%d"
    )

    columns = [
        "Date", "open", "high", "low",
        "close", "adj_close", "volume"
    ]

    df = df[columns].copy()
    df.insert(0, "ticker", ticker)

    # Save raw downloaded data locally
    df.to_csv(cache_file, index=False)

    return df


def fetch_multiple(
    tickers: list[str],
    start: str = "2018-01-01",
) -> pd.DataFrame:
    """Fetch and combine data for multiple tickers."""

    frames = []

    for ticker in tickers:
        try:
            frames.append(fetch_ticker(ticker, start=start))
        except Exception as error:
            print(f"Failed: {ticker} - {error}")

    if not frames:
        raise RuntimeError("No ticker data could be fetched.")

    return pd.concat(frames, ignore_index=True)
