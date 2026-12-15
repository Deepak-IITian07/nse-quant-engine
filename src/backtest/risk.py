
import pandas as pd


def apply_position_limits(
    weights,
    max_weight=0.20,
    max_gross_exposure=1.0,
):
    """
    Cap individual stock weights and total gross exposure.
    Assumes long-only weights.
    """
    if not 0 < max_weight <= 1:
        raise ValueError("max_weight must be between 0 and 1.")

    if not 0 < max_gross_exposure:
        raise ValueError("max_gross_exposure must be positive.")

    limited = weights.clip(lower=0, upper=max_weight)

    # Scale down rows exceeding the gross exposure limit.
    gross = limited.abs().sum(axis=1)
    scale = (max_gross_exposure / gross.replace(0, float("nan"))).clip(
        upper=1.0
    ).fillna(1.0)

    limited = limited.mul(scale, axis=0)

    # Log whenever a limit changes the requested allocation.
    changed = (limited - weights).abs().gt(1e-12).any(axis=1)

    for date in weights.index[changed]:
        print(f"Risk limit bound on {date}: portfolio weights adjusted.")

    return limited


def apply_drawdown_stop(weights, equity, max_drawdown=0.15):
    """
    Set desired weights to zero once the observed equity drawdown
    reaches the configured threshold.

    equity must represent equity known at each date.
    """
    if not 0 < max_drawdown < 1:
        raise ValueError("max_drawdown must be between 0 and 1.")

    if not weights.index.equals(equity.index):
        raise ValueError("Weights and equity indexes must match.")

    running_peak = equity.cummax()
    drawdown = equity / running_peak - 1.0

    stopped = drawdown <= -max_drawdown

    result = weights.copy()
    result.loc[stopped, :] = 0.0

    for date in weights.index[stopped]:
        print(f"Drawdown stop triggered on {date}.")

    return result
