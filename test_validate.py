import pandas as pd

from src.pipeline.validate import validate_data

def make_test_data():
    rows = [
        # Normal observations
        ["A", "2026-01-01", 100, 105, 95, 100, 100, 1000],
        ["A", "2026-01-02", 100, 105, 95, 100, 100, 1000],
        ["A", "2026-01-03", 100, 105, 95, 100, 100, 1000],

        # B has a missing date: Jan 2
        ["B", "2026-01-01", 100, 105, 95, 100, 100, 1000],
        ["B", "2026-01-03", 100, 105, 95, 100, 100, 1000],

        # C has an extreme return
        ["C", "2026-01-01", 100, 105, 95, 100, 100, 1000],
        ["C", "2026-01-02", 130, 135, 125, 130, 130, 1000],
        ["C", "2026-01-03", 130, 135, 125, 130, 130, 1000],

        # D has invalid prices
        ["D", "2026-01-01", 100, 90, 95, 100, 100, 1000],
        ["D", "2026-01-02", 100, 105, 95, 100, 100, 1000],
    ]

    columns = [
        "ticker", "date", "open", "high", "low",
        "close", "adj_close", "volume"
    ]

    df = pd.DataFrame(rows, columns=columns)

    # Add a duplicate record
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    return df

df = make_test_data()

cleaned, report = validate_data(df, stale_days=2)

print("\nIssues found:")
for issue, count in report["issue_counts"].items():
    print(f"{issue}: {count}")

print("\nSample flags:")
for flag in report["flags"]:
    print(flag)

assert "duplicate" in report["issue_counts"]
assert "missing_day" in report["issue_counts"]
assert "invalid_ohlc" in report["issue_counts"]
assert "extreme_return" in report["issue_counts"]
assert "stale_price" in report["issue_counts"]

# Verify drop policy
cleaned_drop, report_drop = validate_data(
    df,
    stale_days=2,
    policies={"invalid_ohlc": "drop"}
)

assert len(cleaned_drop) < len(df)

print("\nAll validation checks passed.")