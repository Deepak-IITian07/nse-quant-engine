
import pandas as pd


def calculate_turnover(positions):
    """
    Daily turnover = sum of absolute changes in portfolio weights.
    """
    previous = positions.shift(1).fillna(0.0)
    return (positions - previous).abs().sum(axis=1)


def apply_transaction_costs(
    gross_returns,
    positions,
    cost_bps=10,
    slippage_bps=0,
):
    """
    Calculate net returns after transaction costs and slippage.

    1 basis point = 0.01%.
    """
    if cost_bps < 0 or slippage_bps < 0:
        raise ValueError("Costs cannot be negative.")

    total_bps = cost_bps + slippage_bps
    cost_rate = total_bps / 10_000

    turnover = calculate_turnover(positions)
    transaction_cost = turnover * cost_rate

    net_returns = gross_returns - transaction_cost

    return pd.DataFrame({
        "gross_return": gross_returns,
        "turnover": turnover,
        "transaction_cost": transaction_cost,
        "net_return": net_returns,
    })
