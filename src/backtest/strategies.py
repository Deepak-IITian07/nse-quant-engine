
import pandas as pd


def sma_crossover(prices, fast_window=20, slow_window=50):
    """
    Long-only SMA strategy.
    Weight = 1 when fast SMA > slow SMA, otherwise 0.
    """
    if fast_window <= 0 or slow_window <= fast_window:
        raise ValueError("Require 0 < fast_window < slow_window.")

    fast = prices.rolling(
        window=fast_window,
        min_periods=fast_window
    ).mean()

    slow = prices.rolling(
        window=slow_window,
        min_periods=slow_window
    ).mean()

    signals = (fast > slow).astype(float)

    # Do not invest until both averages are available.
    valid = slow.notna()
    return signals.where(valid, 0.0)


def cross_sectional_momentum(
    prices,
    lookback=126,
    top_k=3,
):
    """
    Rank tickers by their past lookback-period return.
    Hold the top-k stocks with equal weights.
    Rebalance at each month-end observation.

    Signals are generated using information through that date.
    The engine applies them on the next trading day.
    """
    if lookback <= 0:
        raise ValueError("lookback must be positive.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    # Return over the lookback period.
    momentum = prices.pct_change(
        periods=lookback,
        fill_method=None
    )

    # Identify the last available trading date in each month.
    month_ends = prices.groupby(
        prices.index.to_period("M")
    ).tail(1).index

    weights = pd.DataFrame(
        float("nan"),
        index=prices.index,
        columns=prices.columns
    )

    for date in month_ends:
        scores = momentum.loc[date].dropna()

        # Reset every stock's allocation at each rebalance.
        weights.loc[date] = 0.0

        if scores.empty:
            continue

        selected = scores.nlargest(
            min(top_k, len(scores))
        ).index

        weights.loc[date, selected] = 1.0 / len(selected)

    return weights.ffill().fillna(0.0)
