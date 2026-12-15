
from pathlib import Path

directories = [
    "src/pipeline",
    "src/backtest",
    "src/utils",
    "tests",
    "data/raw",
    "reports",
]

files = [
    "src/__init__.py",
    "src/pipeline/__init__.py",
    "src/backtest/__init__.py",
    "src/utils/__init__.py",
    "src/pipeline/fetch.py",
    "src/pipeline/validate.py",
    "src/pipeline/store.py",
    "src/backtest/engine.py",
    "src/backtest/strategies.py",
    "src/backtest/costs.py",
    "src/backtest/risk.py",
    "src/backtest/metrics.py",
    "src/utils/rolling.py",
    "tests/__init__.py",
    "cli.py",
    "README.md",
    "requirements.txt",
    "NOTES.md",
    ".gitignore",
]

for directory in directories:
    Path(directory).mkdir(parents=True, exist_ok=True)

for file in files:
    Path(file).touch(exist_ok=True)

print("Project structure created successfully!")
