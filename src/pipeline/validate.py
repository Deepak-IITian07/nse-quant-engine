import json
import math
import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = Path("data/market_data.db")
REPORT_DIR = Path("reports")

# Default behavior: report suspicious data but do not remove it.
DEFAULT_POLICIES = {
    "duplicate": "warn",
    "non_positive_price": "warn",
    "invalid_ohlc": "warn",
    "extreme_return": "warn",
    "stale_price": "warn",
}

def add_flag(flags, ticker, date, issue, reason):
    flags.append({
        "ticker": str(ticker),
        "date": str(date),
        "issue": issue,
        "reason": reason,
    })

def validate_data(df, stale_days=5, policies=None):
    """
    Validate market data.

    Returns:
        cleaned_df: DataFrame after applying drop/warn policies.
        report: Dictionary containing all detected issues.
    """
    policies = {**DEFAULT_POLICIES, **(policies or {})}
    flags = []

    required_columns = {
        "ticker", "date", "open", "high", "low",
        "close", "adj_close", "volume"
    }
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    # Track rows that should be removed under the selected policies.
    drop_indices = set()

    # 1. Duplicate ticker/date records
    duplicate_mask = df.duplicated(
        subset=["ticker", "date"], keep="first"
    )

    for idx in df.index[duplicate_mask]:
        row = df.loc[idx]
        add_flag(
            flags, row["ticker"], row["date"],
            "duplicate", "Repeated ticker/date record."
        )
        if policies.get("duplicate") == "drop":
            drop_indices.add(idx)

    # 2. Non-positive prices
    price_columns = ["open", "high", "low", "close", "adj_close"]

    for idx, row in df.iterrows():
        invalid = [
            col for col in price_columns
            if pd.notna(row[col]) and row[col] <= 0
        ]

        if invalid:
            add_flag(
                flags, row["ticker"], row["date"],
                "non_positive_price",
                f"Non-positive values in: {', '.join(invalid)}."
            )
            if policies.get("non_positive_price") == "drop":
                drop_indices.add(idx)

    # 3. OHLC consistency
    for idx, row in df.iterrows():
        if any(pd.isna(row[col]) for col in ["high", "low", "close"]):
            continue

        problems = []

        if row["high"] < row["low"]:
            problems.append("high is below low")

        if row["close"] < row["low"] or row["close"] > row["high"]:
            problems.append("close is outside the low-high range")

        if problems:
            add_flag(
                flags, row["ticker"], row["date"],
                "invalid_ohlc", "; ".join(problems) + "."
            )
            if policies.get("invalid_ohlc") == "drop":
                drop_indices.add(idx)

    # 4. Missing dates using the union of observed dates.
    tickers = sorted(df["ticker"].dropna().unique())
    all_dates = sorted(df["date"].dropna().unique())

    if tickers:
        presence = df.groupby("date")["ticker"].nunique()
        minimum_tickers_present = math.ceil(len(tickers) / 2)

        for date in all_dates:
            present = set(
                df.loc[df["date"] == date, "ticker"].dropna().unique()
            )

            # Only treat a date as a likely market day if at least
            # half of the tickers have observations.
            if len(present) >= minimum_tickers_present:
                for ticker in tickers:
                    if ticker not in present:
                        add_flag(
                            flags, ticker, date,
                            "missing_day",
                            "Ticker has no row although at least half "
                            "of the tracked tickers have data on this date."
                        )

    # Use adjusted close for return and stale-price checks.
    # Work on sorted data and ignore duplicate records after the first.
    working = (
        df.drop_duplicates(subset=["ticker", "date"], keep="first")
        .sort_values(["ticker", "date"])
    )

    # 5. Extreme daily returns
    for ticker, group in working.groupby("ticker"):
        returns = group["adj_close"].pct_change()

        for idx, daily_return in returns.items():
            if pd.notna(daily_return) and abs(daily_return) > 0.20:
                row = group.loc[idx]
                add_flag(
                    flags, ticker, row["date"],
                    "extreme_return",
                    f"Daily adjusted-close return is "
                    f"{daily_return:.2%}, beyond the +/-20% threshold."
                )
                if policies.get("extreme_return") == "drop":
                    drop_indices.add(idx)

    # 6. Stale prices: repeated adjusted close for consecutive observations.
    for ticker, group in working.groupby("ticker"):
        previous = group["adj_close"].shift(1)
        unchanged = (
            group["adj_close"].notna()
            & previous.notna()
            & group["adj_close"].eq(previous)
        )

        streak = unchanged.groupby((~unchanged).cumsum()).cumsum()

        for idx in group.index[streak >= stale_days]:
            row = group.loc[idx]
            add_flag(
                flags, ticker, row["date"],
                "stale_price",
                f"Adjusted close has remained unchanged for at least "
                f"{stale_days} consecutive observations."
            )
            if policies.get("stale_price") == "drop":
                drop_indices.add(idx)

    cleaned_df = df.drop(index=drop_indices).copy()

    counts = {}
    for flag in flags:
        counts[flag["issue"]] = counts.get(flag["issue"], 0) + 1

    report = {
        "rows_checked": int(len(df)),
        "rows_after_policy": int(len(cleaned_df)),
        "tickers_checked": int(len(tickers)),
        "issues_found": int(len(flags)),
        "issue_counts": counts,
        "policies": policies,
        "flags": flags,
    }

    return cleaned_df, report

def save_reports(report):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = REPORT_DIR / "quality_report.json"
    markdown_path = REPORT_DIR / "quality_summary.md"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    lines = [
        "# Market Data Quality Summary",
        "",
        f"- Rows checked: {report['rows_checked']}",
        f"- Rows after policy: {report['rows_after_policy']}",
        f"- Tickers checked: {report['tickers_checked']}",
        f"- Total issues: {report['issues_found']}",
        "",
        "## Issues by type",
        "",
    ]

    if report["issue_counts"]:
        for issue, count in sorted(report["issue_counts"].items()):
            lines.append(f"- **{issue}**: {count}")
    else:
        lines.append("No issues detected.")

    lines.extend(["", "## Policies", ""])

    for issue, policy in report["policies"].items():
        lines.append(f"- {issue}: `{policy}`")

    lines.extend(["", "## Flag details", ""])

    for flag in report["flags"]:
        lines.append(
            f"- `{flag['ticker']}` on `{flag['date']}` — "
            f"**{flag['issue']}**: {flag['reason']}"
        )

    markdown_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"JSON report saved: {json_path}")
    print(f"Markdown report saved: {markdown_path}")

def validate_database(policies=None, stale_days=5):
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found: {DB_PATH}. Run the fetch task first."
        )

    with sqlite3.connect(DB_PATH) as connection:
        df = pd.read_sql_query(
            "SELECT ticker, date, open, high, low, close, "
            "adj_close, volume FROM prices",
            connection,
        )

    cleaned_df, report = validate_data(
        df, stale_days=stale_days, policies=policies
    )

    save_reports(report)

    print("\nValidation complete.")
    print(f"Rows checked: {report['rows_checked']}")
    print(f"Issues found: {report['issues_found']}")
    print(f"Rows after policy: {report['rows_after_policy']}")

    return cleaned_df, report

if __name__ == "__main__":
    validate_database()