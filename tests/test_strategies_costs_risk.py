
import pandas as pd
import pytest

from src.backtest.strategies import (
    sma_crossover,
    cross_sectional_momentum,
)
from src.backtest.costs import (
    calculate_turnover,
    apply_transaction_costs,
)
from src.backtest.risk import (
    apply_position_limits,
    apply_drawdown_stop,
)


def test_sma_crossover():
    prices = pd.DataFrame({
        "A": [10, 11, 12, 13, 14, 15],
    })

    signals = sma_crossover(
        prices,
        fast_window=2,
        slow_window=3,
    )

    assert signals.iloc[0, 0] == 0
    assert signals.iloc[-1, 0] == 1


def test_momentum_selects_top_stock():
    dates = pd.date_range("2026-01-01", periods=4, freq="D")

    prices = pd.DataFrame({
        "A": [100, 110, 120, 130],
        "B": [100, 90, 80, 70],
    }, index=dates)

    signals = cross_sectional_momentum(
        prices,
        lookback=1,
        top_k=1,
    )

    # Last date ranks A above B.
    assert signals.loc[dates[-1], "A"] == 1
    assert signals.loc[dates[-1], "B"] == 0


def test_transaction_costs_reduce_returns():
    dates = pd.date_range("2026-01-01", periods=2)

    gross = pd.Series([0.01, 0.02], index=dates)

    positions = pd.DataFrame({
        "A": [1.0, 0.0],
    }, index=dates)

    result = apply_transaction_costs(
        gross,
        positions,
        cost_bps=10,
    )

    assert (result["net_return"] <= result["gross_return"]).all()
    assert result.loc[dates[1], "turnover"] == 1.0
    assert result.loc[dates[1], "transaction_cost"] == pytest.approx(0.001)


def test_position_limits():
    weights = pd.DataFrame({
        "A": [0.8],
        "B": [0.8],
    })

    result = apply_position_limits(
        weights,
        max_weight=0.4,
        max_gross_exposure=0.6,
    )

    assert result.iloc[0].max() <= 0.4
    assert result.iloc[0].sum() == pytest.approx(0.6)


def test_drawdown_stop():
    dates = pd.date_range("2026-01-01", periods=3)

    weights = pd.DataFrame({
        "A": [1.0, 1.0, 1.0],
    }, index=dates)

    equity = pd.Series([100, 80, 70], index=dates)

    result = apply_drawdown_stop(
        weights,
        equity,
        max_drawdown=0.15,
    )

    assert result.loc[dates[0], "A"] == 1.0
    assert result.loc[dates[1], "A"] == 0.0
    assert result.loc[dates[2], "A"] == 0.0
