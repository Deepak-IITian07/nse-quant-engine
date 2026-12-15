
import argparse
import sqlite3

import pandas as pd

from src.backtest.engine import build_price_matrix, run_backtest
from src.backtest.strategies import (
    sma_crossover,
    cross_sectional_momentum,
)
from src.backtest.costs import apply_transaction_costs
from src.backtest.metrics import (
    calculate_metrics,
    build_buy_and_hold_benchmark,
    plot_equity_curves,
)


def main():
    parser = argparse.ArgumentParser(description="NSE Quant Backtester")
    parser.add_argument(
        "--strategy",
        choices=["sma", "momentum"],
        default="momentum",
    )
    parser.add_argument("--cost-bps", type=float, default=10)
    args = parser.parse_args()

    # 1. Load stored market data
    with sqlite3.connect("data/market_data.db") as conn:
        df = pd.read_sql_query(
            "SELECT ticker, date, adj_close FROM prices ORDER BY date",
            conn,
        )

    if df.empty:
        raise ValueError("No market data found. Run the fetch pipeline first.")

    # 2. Build price matrix
    prices = build_price_matrix(df)

    # 3. Generate strategy signals
    if args.strategy == "sma":
        signals = sma_crossover(prices)
    else:
        signals = cross_sectional_momentum(prices)

    # 4. Run backtest
    results = run_backtest(prices, signals)
    gross_returns = results["portfolio_return"]
    gross_equity = results["equity"]

    # Engine applies signals one day later
    positions = signals.reindex(
        index=prices.index,
        columns=prices.columns,
    ).shift(1).fillna(0.0)

    # 5. Calculate transaction costs
    cost_results = apply_transaction_costs(
        gross_returns,
        positions,
        cost_bps=args.cost_bps,
    )

    net_returns = cost_results["net_return"]
    net_equity = 100_000 * (1 + net_returns).cumprod()

    # 6. Build benchmark
    benchmark = build_buy_and_hold_benchmark(prices)

    # 7. Calculate metrics
    metrics = calculate_metrics(net_returns, net_equity, positions)

    print(f"\nStrategy: {args.strategy}")
    print("\nNet Performance:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}" if pd.notna(value) else f"{name}: N/A")

    # 8. Save equity chart
    plot_equity_curves(
        gross_equity,
        net_equity,
        benchmark,
        save_path="reports/equity_curve.png",
    )

    print("\nChart saved to reports/equity_curve.png")


if __name__ == "__main__":
    main()
