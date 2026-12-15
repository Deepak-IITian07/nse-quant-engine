
import pandas as pd


def build_price_matrix(df):
    """
    Convert long-format market data into a date x ticker price matrix.

    Input columns:
        ticker, date, adj_close
    """
    required = {"ticker", "date", "adj_close"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])

    if data.duplicated(["date", "ticker"]).any():
        raise ValueError("Duplicate ticker/date records found.")

    prices = data.pivot(
        index="date",
        columns="ticker",
        values="adj_close",
    )

    return prices.sort_index()


def run_backtest(prices, signals, initial_capital=100_000):
    """
    Run a vectorized portfolio backtest.

    prices:
        DataFrame indexed by date, with one column per ticker.

    signals:
        DataFrame with the same date index and ticker columns.
        Each value represents the desired portfolio weight.

    Signals from day t are applied from day t+1.
    """
    if initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")

    if prices.empty:
        raise ValueError("Price data is empty.")

    if prices.index.has_duplicates:
        raise ValueError("Price dates must be unique.")

    if signals.index.has_duplicates:
        raise ValueError("Signal dates must be unique.")

    if not prices.index.is_monotonic_increasing:
        raise ValueError("Price dates must be sorted.")

    if not signals.index.is_monotonic_increasing:
        raise ValueError("Signal dates must be sorted.")

    # Align signals to the available prices.
    signals = signals.reindex(
        index=prices.index,
        columns=prices.columns,
    )

    # Calculate daily asset returns.
    asset_returns = prices.pct_change(fill_method=None)

    # Apply signals one trading day later.
    positions = signals.shift(1).fillna(0.0)

    # Each stock's contribution to portfolio returns.
    weighted_returns = positions * asset_returns

    # Sum across all stocks for each date.
    portfolio_returns = weighted_returns.sum(axis=1)

    # No return is earned on the first day because no prior
    # price observation exists.
    portfolio_returns = portfolio_returns.fillna(0.0)

    # Compound daily returns into portfolio equity.
    equity = initial_capital * (1 + portfolio_returns).cumprod()

    results = pd.DataFrame({
        "portfolio_return": portfolio_returns,
        "equity": equity,
    })

    return results
