
from src.pipeline.fetch import fetch_multiple
from src.pipeline.store import save_prices, DB_PATH

import sqlite3

tickers = ["RELIANCE.NS", "TCS.NS"]

df = fetch_multiple(tickers)

print("\nDownloaded data:")
print(df.head())

save_prices(df)

# Run the same save operation again
save_prices(df)

with sqlite3.connect(DB_PATH) as conn:
    count = conn.execute(
        "SELECT COUNT(*) FROM prices"
    ).fetchone()[0]

    print("\nTotal database records:", count)

    print(conn.execute(
        "SELECT ticker, COUNT(*) FROM prices GROUP BY ticker"
    ).fetchall())