
import argparse
import sqlite3

import pandas as pd

from src.pipeline.fetch import fetch_multiple
from src.pipeline.store import initialize_database, save_prices
from src.pipeline.validate import validate_database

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


def fetch_command(args):
    """Fetch market data and save it to SQLite."""
    if args.tickers == "nifty20":
        tickers = [
            "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS",
            "ICICIBANK.NS", "INFY.NS", "ITC.NS",
            "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
            "LT.NS", "AXISBANK.NS", "HINDUNILVR.NS",
            "BAJFINANCE.NS", "MARUTI.NS", "ASIANPAINT.NS",
            "SUNPHARMA.NS", "TITAN.NS", "ULTRACEMCO.NS",
            "NTPC.NS", "TATAMOTORS.NS",
        ]
    else:
        tickers = [ticker.strip().upper() for ticker in args.tickers.split(",")]

    initialize_database()

    df = fetch_multiple(tickers, start=args.start or "2018-01-01")

    if df.empty:
        raise ValueError("No market data was fetched.")

    if args.start:
      df = df[df["Date"] >= args.start]

    if df.empty:
        raise ValueError("No data found in the requested date range.")

    save_prices(df)

    print(f"Fetched and stored {len(df)} rows for {df['ticker'].nunique()} tickers.")


def validate_command(args):
    """Run data quality validation on the stored database."""
    report = validate_database()

    print("Data validation completed.")
    print("Reports saved to reports/quality_report.json and reports/quality_summary.md")


def backtest_command(args):
    """Run the existing backtesting workflow."""
    with sqlite3.connect("data/market_data.db") as conn:
        df = pd.read_sql_query(
            "SELECT ticker, date, adj_close FROM prices ORDER BY date",
            conn,
        )

    if df.empty:
        raise ValueError("No market data found. Run the fetch command first.")

    prices = build_price_matrix(df)

    if args.strategy == "sma":
        signals = sma_crossover(prices)
    else:
        signals = cross_sectional_momentum(prices)

    results = run_backtest(prices, signals)
    gross_returns = results["portfolio_return"]
    gross_equity = results["equity"]

    positions = signals.reindex(
        index=prices.index,
        columns=prices.columns,
    ).shift(1).fillna(0.0)

    cost_results = apply_transaction_costs(
        gross_returns,
        positions,
        cost_bps=args.cost_bps,
    )

    net_returns = cost_results["net_return"]
    net_equity = 100_000 * (1 + net_returns).cumprod()

    benchmark = build_buy_and_hold_benchmark(prices)

    metrics = calculate_metrics(net_returns, net_equity, positions)

    print(f"\nStrategy: {args.strategy}")
    print("\nNet Performance:")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}" if pd.notna(value) else f"{name}: N/A")

    plot_equity_curves(
        gross_equity,
        net_equity,
        benchmark,
        save_path="reports/equity_curve.png",
    )

    print("\nChart saved to reports/equity_curve.png")


def main():
    parser = argparse.ArgumentParser(description="NSE Quant Backtester")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Fetch command
    fetch_parser = subparsers.add_parser("fetch", help="Fetch NSE market data")
    fetch_parser.add_argument(
        "--tickers",
        default="nifty20",
        help="Use nifty20 or provide comma-separated NSE tickers",
    )
    fetch_parser.add_argument("--start", help="Start date YYYY-MM-DD")
    fetch_parser.set_defaults(func=fetch_command)

    # Validate command
    validate_parser = subparsers.add_parser(
        "validate",
        help="Validate stored market data",
    )
    validate_parser.set_defaults(func=validate_command)

    # Backtest command
    backtest_parser = subparsers.add_parser(
        "backtest",
        help="Run a trading strategy backtest",
    )
    backtest_parser.add_argument(
        "--strategy",
        choices=["sma", "momentum"],
        default="momentum",
    )
    backtest_parser.add_argument("--cost-bps", type=float, default=10)
    backtest_parser.set_defaults(func=backtest_command)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
