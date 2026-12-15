
import pandas as pd
import pytest

from src.utils.rolling import (
    rolling_mean,
    rolling_max,
    find_date_index,
)


def test_rolling_mean_matches_pandas():
    values = [2, 4, 6, 8, 10]
    result = rolling_mean(values, 3)

    expected = pd.Series(values).rolling(3).mean().tolist()

    assert result[:2] == [None, None]
    assert result[2:] == pytest.approx(expected[2:])


def test_rolling_max_matches_pandas():
    values = [2, 5, 1, 7, 3, 9]
    result = rolling_max(values, 3)

    expected = pd.Series(values).rolling(3).max().tolist()

    assert result[:2] == [None, None]
    assert result[2:] == expected[2:]


def test_find_date_index():
    dates = pd.date_range("2026-01-01", periods=5).tolist()

    assert find_date_index(dates, dates[2]) == 2
    assert find_date_index(dates, dates[0]) == 0
    assert find_date_index(dates, pd.Timestamp("2026-01-10")) == -1


def test_invalid_window():
    with pytest.raises(ValueError):
        rolling_mean([1, 2, 3], 0)

    with pytest.raises(ValueError):
        rolling_max([1, 2, 3], 0)
