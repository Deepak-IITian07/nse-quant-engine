import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.backtest.metrics import (
    build_buy_and_hold_benchmark,
    calculate_metrics,
    plot_equity_curves,
)


def test_calculate_metrics_cagr_with_known_values():
    daily_return = 1.01 ** (1 / 252) - 1
    returns = pd.Series([daily_return] * 252)
    equity = pd.Series(100 * ((1 + daily_return) ** np.arange(253)))

    result = calculate_metrics(returns, equity)

    assert result["cagr"] == pytest.approx(0.01)


def test_calculate_metrics_annualized_volatility():
    returns = pd.Series([0.01, -0.02, 0.03, 0.0])
    equity = pd.Series([100, 101, 99, 102])

    result = calculate_metrics(returns, equity)

    expected = returns.std(ddof=1) * np.sqrt(252)
    assert result["annualized_volatility"] == pytest.approx(expected)


def test_calculate_metrics_sharpe_ratio_with_zero_risk_free_rate():
    returns = pd.Series([0.01, 0.02, -0.01, 0.03])
    equity = pd.Series([100, 101, 103, 102, 105])

    result = calculate_metrics(returns, equity)

    expected = returns.mean() / returns.std(ddof=1) * np.sqrt(252)
    assert result["sharpe_ratio"] == pytest.approx(expected)


def test_calculate_metrics_maximum_drawdown():
    returns = pd.Series([0.0] * 4)
    equity = pd.Series([100, 120, 90, 80])

    result = calculate_metrics(returns, equity)

    assert result["max_drawdown"] == pytest.approx(80 / 120 - 1)


def test_calculate_metrics_average_daily_turnover():
    returns = pd.Series([0.0, 0.01, -0.01])
    equity = pd.Series([100, 101, 100])
    positions = pd.DataFrame({
        "A": [0.5, 1.0, 1.0],
        "B": [0.5, 0.0, 0.0],
    })

    result = calculate_metrics(returns, equity, positions)

    assert result["average_daily_turnover"] == pytest.approx(2 / 3)


def test_build_buy_and_hold_benchmark_equal_weights_without_rebalancing():
    dates = pd.date_range("2026-01-01", periods=3)
    prices = pd.DataFrame({
        "A": [10, 11, 12],
        "B": [20, 10, 20],
    }, index=dates)

    result = build_buy_and_hold_benchmark(prices, initial_capital=100_000)

    expected = pd.Series(
        [100_000.0, 80_000.0, 110_000.0],
        index=dates,
        name="benchmark_equity",
    )
    pd.testing.assert_series_equal(result, expected)


def test_build_buy_and_hold_benchmark_handles_missing_prices():
    dates = pd.date_range("2026-01-01", periods=3)
    prices = pd.DataFrame({
        "A": [10, np.nan, 12],
        "B": [20, 10, 20],
    }, index=dates)

    result = build_buy_and_hold_benchmark(prices, initial_capital=100_000)

    assert result.tolist() == pytest.approx([100_000, 75_000, 110_000])


def test_plot_equity_curves_creates_parent_directories_and_closes_figure(
    tmp_path,
):
    dates = pd.date_range("2026-01-01", periods=2)
    equity = pd.Series([100, 105], index=dates)
    output_path = tmp_path / "nested" / "equity.png"
    figures_before = set(plt.get_fignums())

    plot_equity_curves(
        equity,
        equity * 0.99,
        equity * 1.01,
        save_path=output_path,
    )

    assert output_path.is_file()
    assert set(plt.get_fignums()) == figures_before


def test_calculate_metrics_handles_empty_and_invalid_values():
    result = calculate_metrics(
        pd.Series(dtype=float),
        pd.Series(dtype=float),
    )

    assert all(np.isnan(value) for value in result.values())

    result = calculate_metrics(
        pd.Series([np.nan, np.inf, 0.01, 0.01]),
        pd.Series([100, np.nan, 101, 102]),
        pd.DataFrame({"A": [np.nan, np.inf, 0.5, 0.5]}),
    )
    assert result["cagr"] == pytest.approx((102 / 100) ** (252 / 2) - 1)
    assert result["average_daily_turnover"] == pytest.approx(0.125)


def test_calculate_metrics_zero_volatility_has_zero_sharpe():
    returns = pd.Series([0.0, 0.0, 0.0])
    equity = pd.Series([100, 100, 100])

    result = calculate_metrics(returns, equity)

    assert result["annualized_volatility"] == 0
    assert result["sharpe_ratio"] == 0


@pytest.mark.parametrize(
    ("prices", "initial_capital"),
    [
        (pd.DataFrame(), 100_000),
        (pd.DataFrame({"A": [np.nan]}), 100_000),
        (pd.DataFrame({"A": [0]}), 100_000),
        (pd.DataFrame({"A": [10]}), 0),
    ],
)
def test_build_buy_and_hold_benchmark_rejects_invalid_inputs(
    prices,
    initial_capital,
):
    with pytest.raises(ValueError):
        build_buy_and_hold_benchmark(prices, initial_capital)
