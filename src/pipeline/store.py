import sqlite3
from pathlib import Path

import pandas as pd


DB_PATH = Path("data/market_data.db")


def initialize_database():
    """Create database and prices table."""

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prices (
                ticker TEXT NOT NULL,
                date TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                adj_close REAL,
                volume INTEGER,
                PRIMARY KEY (ticker, date)
            )
        """)


def save_prices(df: pd.DataFrame):
    """Insert or update historical prices."""

    initialize_database()

    records = df[[
        "ticker", "Date", "open", "high",
        "low", "close", "adj_close", "volume"
    ]].copy()

    records["Date"] = pd.to_datetime(
        records["Date"]
    ).dt.strftime("%Y-%m-%d")

    records = records.astype(object).where(
        pd.notna(records), None
    )

    rows = list(records.itertuples(index=False, name=None))

    with sqlite3.connect(DB_PATH) as conn:
        conn.executemany("""
            INSERT INTO prices (
                ticker, date, open, high, low,
                close, adj_close, volume
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)

            ON CONFLICT(ticker, date)
            DO UPDATE SET
                open = excluded.open,
                high = excluded.high,
                low = excluded.low,
                close = excluded.close,
                adj_close = excluded.adj_close,
                volume = excluded.volume
        """, rows)

    print(f"Stored {len(rows)} records successfully.")
