
import pandas as pd
import pytest

from src.backtest.engine import build_price_matrix, run_backtest


def test_known_backtest_result():
    dates = pd.date_range("2026-01-01", periods=4)

    prices = pd.DataFrame({
        "A": [100, 110, 105, 115],
    }, index=dates)

    signals = pd.DataFrame({
        "A": [1, 0, 1, 1],
    }, index=dates)

    result = run_backtest(prices, signals, initial_capital=1000)

    # Day 1: no position applied.
    # Day 2: Day 1 signal = 1, so earn 10%.
    # Day 3: Day 2 signal = 0, so earn 0%.
    # Day 4: Day 3 signal = 1, so earn 115/105 - 1.
    expected_equity = [
        1000,
        1100,
        1100,
        1100 * (115 / 105),
    ]

    assert result["equity"].tolist() == pytest.approx(expected_equity)


def test_no_lookahead_bias():
    dates = pd.date_range("2026-01-01", periods=4)

    prices = pd.DataFrame({
        "A": [100, 110, 105, 115],
    }, index=dates)

    signals = pd.DataFrame({
        "A": [1, 0, 1, 1],
    }, index=dates)

    original = run_backtest(prices, signals)

    # Change the signal on Day 4.
    changed_signals = signals.copy()
    changed_signals.iloc[3, 0] = 999

    changed = run_backtest(prices, changed_signals)

    # A Day 4 signal cannot affect Day 4 returns.
    assert original["portfolio_return"].iloc[3] == pytest.approx(
        changed["portfolio_return"].iloc[3]
    )


def test_build_price_matrix():
    data = pd.DataFrame({
        "ticker": ["A", "B", "A", "B"],
        "date": [
            "2026-01-01", "2026-01-01",
            "2026-01-02", "2026-01-02",
        ],
        "adj_close": [100, 200, 110, 220],
    })

    prices = build_price_matrix(data)

    assert prices.shape == (2, 2)
    assert prices.loc[pd.Timestamp("2026-01-01"), "A"] == 100
    assert prices.loc[pd.Timestamp("2026-01-02"), "B"] == 220


def test_empty_prices_rejected():
    prices = pd.DataFrame()
    signals = pd.DataFrame()

    with pytest.raises(ValueError):
        run_backtest(prices, signals)
