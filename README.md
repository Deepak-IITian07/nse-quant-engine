# NSE Quant Engine

A Python-based quantitative research and backtesting engine for NSE-listed stocks. The project builds a market-data pipeline, validates historical prices, backtests trading strategies, accounts for transaction costs, and evaluates portfolio performance.

## Features

- **Market Data Pipeline:** Fetch and store historical OHLCV data.
- **Data Validation:** Detect duplicate records, invalid OHLC prices, missing observations, extreme returns, and stale prices.
- **Backtesting Engine:** Vectorized portfolio backtesting with next-day signal execution to avoid lookahead bias.
- **Trading Strategies:**
  - Simple Moving Average (SMA) Crossover
  - Cross-Sectional Momentum
- **Transaction Costs:** Models brokerage costs and slippage using basis points.
- **Performance Metrics:** CAGR, annualized volatility, Sharpe ratio, maximum drawdown, and average daily turnover.
- **Benchmarking:** Equal-capital buy-and-hold benchmark.
- **Visualization:** Generates equity curve comparisons.

## Tech Stack

Python, pandas, NumPy, SQLite, yfinance, Matplotlib, pytest, argparse.

## Project Structure

```text
src/
├── pipeline/
│   ├── fetch.py
│   ├── validate.py
│   └── store.py
├── backtest/
│   ├── engine.py
│   ├── strategies.py
│   ├── costs.py
│   ├── risk.py
│   └── metrics.py
└── utils/
    └── rolling.py

tests/
data/
reports/
cli.py
requirements.txt
```

## Setup

Clone the repository:

```bash
git clone https://github.com/Deepak-IITian07/nse-quant-engine.git
cd nse-quant-engine
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Pipeline

### 1. Fetch market data

Fetch the predefined Nifty 20 ticker list:

```bash
python cli.py fetch --tickers nifty20 --start 2019-01-01
```

You can also provide custom tickers:

```bash
python cli.py fetch --tickers RELIANCE.NS,TCS.NS --start 2019-01-01
```

### 2. Validate market data

```bash
python cli.py validate
```

This checks stored data quality and generates validation reports.

### 3. Run a backtest

Run the momentum strategy:

```bash
python cli.py backtest --strategy momentum --cost-bps 10
```

Run the SMA crossover strategy:

```bash
python cli.py backtest --strategy sma --cost-bps 10
```

Available strategies: `momentum`, `sma`.

Backtest results and equity curve plots are saved in the `reports/` directory.

## Sample Backtest Results

Results from the current local dataset:

| Metric | Momentum | SMA |
|---|---:|---:|
| CAGR | 9.54% | 5.12% |
| Annualized Volatility | 20.67% | 26.10% |
| Sharpe Ratio | 0.544 | 0.322 |
| Maximum Drawdown | -37.16% | -53.79% |
| Average Daily Turnover | 0.05% | 5.07% |

These are historical backtest results, not a guarantee of future performance.

## Reports

Generated reports are saved in the `reports/` directory:

- `quality_report.json` — detailed data validation results.
- `quality_summary.md` — human-readable validation summary.
- `equity_curve.png` — gross, net, and benchmark equity curves.

## Testing

Run the complete test suite:

```bash
pytest -v
```

## Limitations

- Historical daily data only.
- Market data is sourced through yfinance.
- No live trading or broker execution integration.
- Results may be affected by survivorship bias, data quality, and market assumptions.
- Backtest performance does not guarantee future returns.

## Disclaimer

This project is intended for quantitative research and educational purposes. It is not investment advice.
