from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest.costs import calculate_turnover


TRADING_DAYS_PER_YEAR = 252


def _finite_numeric_series(values):
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.replace([np.inf, -np.inf], np.nan).dropna()


def calculate_metrics(returns, equity, positions=None):
    """Calculate annualized performance and turnover metrics."""
    if not isinstance(returns, pd.Series) or not isinstance(equity, pd.Series):
        raise ValueError("returns and equity must be pandas Series.")
    if positions is not None and not isinstance(positions, pd.DataFrame):
        raise ValueError("positions must be a pandas DataFrame.")

    daily_returns = _finite_numeric_series(returns)
    valid_equity = _finite_numeric_series(equity)

    cagr = np.nan
    if len(daily_returns) and len(valid_equity) >= 2:
        initial_equity = valid_equity.iloc[0]
        final_equity = valid_equity.iloc[-1]
        if initial_equity > 0 and final_equity >= 0:
            cagr = (
                (final_equity / initial_equity)
                ** (TRADING_DAYS_PER_YEAR / len(daily_returns))
                - 1
            )

    annualized_volatility = np.nan
    sharpe_ratio = np.nan
    if len(daily_returns) >= 2:
        daily_volatility = daily_returns.std(ddof=1)
        if np.isfinite(daily_volatility):
            annualized_volatility = (
                daily_volatility * np.sqrt(TRADING_DAYS_PER_YEAR)
            )
            if daily_volatility == 0:
                sharpe_ratio = 0.0
            else:
                sharpe_ratio = (
                    daily_returns.mean()
                    / daily_volatility
                    * np.sqrt(TRADING_DAYS_PER_YEAR)
                )

    max_drawdown = np.nan
    if not valid_equity.empty:
        running_peak = valid_equity.cummax()
        has_positive_peak = running_peak > 0
        if has_positive_peak.any():
            drawdowns = (
                valid_equity[has_positive_peak]
                / running_peak[has_positive_peak]
                - 1
            )
            max_drawdown = drawdowns.min()

    average_daily_turnover = np.nan
    if positions is not None and not positions.empty:
        numeric_positions = positions.apply(pd.to_numeric, errors="coerce")
        numeric_positions = numeric_positions.replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0.0)
        average_daily_turnover = calculate_turnover(numeric_positions).mean()

    return {
        "cagr": cagr,
        "annualized_volatility": annualized_volatility,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": max_drawdown,
        "average_daily_turnover": average_daily_turnover,
    }


def build_buy_and_hold_benchmark(prices, initial_capital=100_000):
    """Build an equal-capital, no-rebalancing benchmark from adjusted closes."""
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("prices must be a non-empty date x ticker DataFrame.")
    if prices.shape[1] == 0 or prices.columns.has_duplicates:
        raise ValueError("prices must contain unique ticker columns.")
    if (
        isinstance(initial_capital, bool)
        or not isinstance(initial_capital, (int, float, np.number))
        or not np.isfinite(initial_capital)
        or initial_capital <= 0
    ):
        raise ValueError("initial_capital must be a finite positive number.")

    dates = pd.to_datetime(prices.index, errors="coerce")
    if dates.isna().any() or dates.has_duplicates:
        raise ValueError("prices must have valid, unique dates.")

    ordered_prices = prices.copy()
    ordered_prices.index = dates
    ordered_prices = ordered_prices.sort_index()
    numeric_prices = ordered_prices.apply(pd.to_numeric, errors="coerce")

    invalid_values = ordered_prices.notna() & numeric_prices.isna()
    if invalid_values.any().any():
        raise ValueError("prices may contain only numeric values or missing data.")

    price_values = numeric_prices.to_numpy(dtype=float, na_value=np.nan)
    observed_values = price_values[~np.isnan(price_values)]
    if (
        not np.isfinite(observed_values).all()
        or (observed_values <= 0).any()
    ):
        raise ValueError("Observed prices must be finite and positive.")
    if numeric_prices.isna().all(axis=0).any():
        raise ValueError("Every ticker must have at least one available price.")

    first_prices = numeric_prices.bfill().iloc[0]
    normalized_prices = numeric_prices.ffill().div(first_prices).fillna(1.0)
    equity = normalized_prices.mean(axis=1) * initial_capital
    equity.name = "benchmark_equity"
    return equity


def plot_equity_curves(
    gross_equity,
    net_equity,
    benchmark_equity,
    save_path="reports/equity_curve.png",
):
    """Save a comparison plot of gross, net, and benchmark equity."""
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots()
    try:
        axis.plot(gross_equity.index, gross_equity, label="Gross")
        axis.plot(net_equity.index, net_equity, label="Net")
        axis.plot(benchmark_equity.index, benchmark_equity, label="Benchmark")
        axis.set_title("Equity Curves")
        axis.set_xlabel("Date")
        axis.set_ylabel("Equity")
        axis.legend()
        axis.grid(True)
        figure.savefig(output_path, bbox_inches="tight")
    finally:
        plt.close(figure)