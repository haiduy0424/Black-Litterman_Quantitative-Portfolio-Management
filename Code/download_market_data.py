"""Download the market data snapshot used by the BlackAlpha fund model.

Run once:

    python download_market_data.py

The script installs openpyxl or yfinance first if either one is missing.
Output: market_data.xlsx, written to the same folder as this script. Yahoo restates past
adjusted prices after each dividend, so a new download can change results slightly.
Sources: Yahoo Finance (prices, dividends, splits, shares outstanding)
and the Kenneth R. French Data Library (daily three-factor returns).
"""

import importlib.util
import io
import re
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path


def ensure_packages(names):
    """Install missing packages into the Python that is running this script."""
    missing = [name for name in names if importlib.util.find_spec(name) is None]
    if not missing:
        return
    print("Installing missing packages: " + ", ".join(missing))
    command = [sys.executable, "-m", "pip", "install", *missing]
    if subprocess.run(command).returncode != 0:
        raise SystemExit(
            "Installation failed. Run this in the terminal, then start the script again:\n"
            f'& "{sys.executable}" -m pip install {" ".join(missing)}'
        )
    importlib.invalidate_caches()


ensure_packages(["yfinance", "openpyxl"])

import pandas as pd  # noqa: E402
import yfinance as yf  # noqa: E402

START = "2006-12-01"
END = "2025-11-21"  # exclusive, so the last session is 2025-11-20
SHARES_WINDOW = ("2024-01-01", "2024-10-01")
OUTPUT_FOLDER = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUTPUT = OUTPUT_FOLDER / "market_data.xlsx"
MAX_ATTEMPTS = 4

STOCKS = [
    "AAPL", "AMGN", "AMZN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX", "DIS",
    "DOW", "GS", "HD", "HON", "IBM", "INTC", "JNJ", "JPM", "KO", "MCD",
    "MMM", "MRK", "MSFT", "NKE", "NVDA", "PG", "SHW", "TRV", "UNH", "V",
    "VZ", "WMT",
]
MARKET_SERIES = ["^DJI", "^GSPC", "^IRX", "DIA", "SPY", "IXN", "EEM", "ICLN"]
FACTOR_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_daily_CSV.zip"
)


def retry(func, label):
    """Call func, waiting longer after each failure; raise after the last one."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            result = func()
            if result is None or len(result) == 0:
                raise ValueError("no data returned")
            return result
        except Exception as error:
            print(f"  {label}: attempt {attempt} failed ({error})")
            if attempt == MAX_ATTEMPTS:
                raise
            time.sleep(5 * attempt)


def clean_index(data):
    """Return data indexed by plain calendar dates, without a time zone."""
    data = data.copy()
    index = pd.DatetimeIndex(data.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    data.index = index.normalize()
    data.index.name = "Date"
    return data[~data.index.duplicated(keep="last")]


def fetch_history(symbol):
    return clean_index(
        yf.Ticker(symbol).history(
            start=START, end=END, interval="1d", auto_adjust=False, actions=True
        )
    )


def fetch_splits(symbol):
    """All splits to date: Yahoo restates past closes for later splits too."""
    splits = yf.Ticker(symbol).splits
    if splits is None or len(splits) == 0:
        return pd.DataFrame(columns=["Date", "Ticker", "Ratio"])
    splits = clean_index(splits.to_frame("Ratio")).reset_index()
    splits.insert(1, "Ticker", symbol)
    return splits


def fetch_shares(symbol):
    """Last share count reported before the fund's inception date."""
    start, end = SHARES_WINDOW
    shares = clean_index(
        yf.Ticker(symbol).get_shares_full(start=start, end=end).to_frame("Shares")
    ).dropna()
    return {
        "Ticker": symbol,
        "AsOf": shares.index[-1],
        "SharesOutstanding": float(shares["Shares"].iloc[-1]),
    }


def fetch_factors():
    request = urllib.request.Request(FACTOR_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    text = archive.read(archive.namelist()[0]).decode("latin-1")
    rows = [
        [cell.strip() for cell in line.split(",")]
        for line in text.splitlines()
        if re.match(r"^\s*\d{8}\s*,", line)
    ]
    factors = pd.DataFrame(rows).iloc[:, :5]
    factors.columns = ["Date", "Mkt-RF", "SMB", "HML", "RF"]
    factors["Date"] = pd.to_datetime(factors["Date"], format="%Y%m%d")
    factors = factors.set_index("Date").astype(float)
    return factors.loc[START:END]


def main():
    symbols = STOCKS + MARKET_SERIES
    failures = []
    close, adjusted, dividends, splits, shares = {}, {}, {}, [], []

    for number, symbol in enumerate(symbols, start=1):
        print(f"[{number}/{len(symbols)}] {symbol}")
        try:
            history = retry(lambda s=symbol: fetch_history(s), f"{symbol} prices")
        except Exception:
            failures.append(f"{symbol} prices")
            continue
        close[symbol] = history["Close"]
        adjusted[symbol] = history["Adj Close"]
        if "Dividends" in history:
            dividends[symbol] = history["Dividends"]
        if symbol in STOCKS:
            try:
                splits.append(fetch_splits(symbol))
            except Exception:
                failures.append(f"{symbol} splits")
            try:
                shares.append(retry(lambda s=symbol: fetch_shares(s), f"{symbol} shares"))
            except Exception:
                failures.append(f"{symbol} shares outstanding")
        time.sleep(0.5)

    if not close:
        raise SystemExit("No prices were downloaded. Check the internet connection.")

    print("Fama-French factors")
    try:
        factors = retry(fetch_factors, "factors")
    except Exception:
        factors = pd.DataFrame(columns=["Mkt-RF", "SMB", "HML", "RF"])
        factors.index.name = "Date"
        failures.append("Fama-French factors")

    splits = [frame for frame in splits if not frame.empty]
    split_table = (
        pd.concat(splits, ignore_index=True)
        if splits
        else pd.DataFrame(columns=["Date", "Ticker", "Ratio"])
    )
    dividend_table = pd.DataFrame(dividends).sort_index()
    dividend_table = dividend_table[(dividend_table.fillna(0) != 0).any(axis=1)]
    dividend_table.index.name = "Date"
    metadata = pd.DataFrame(
        {
            "Item": ["Downloaded", "yfinance version", "Start", "End (exclusive)", "Missing"],
            "Value": [
                datetime.now().strftime("%Y-%m-%d %H:%M"),
                yf.__version__,
                START,
                END,
                ", ".join(failures) or "none",
            ],
        }
    )

    output = OUTPUT
    try:
        output.open("ab").close()
    except PermissionError:  # the previous file is open in Excel
        output = OUTPUT.with_name(f"market_data_{datetime.now():%H%M%S}.xlsx")

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        metadata.to_excel(writer, sheet_name="Metadata", index=False)
        pd.DataFrame(close).sort_index().to_excel(writer, sheet_name="Close", index_label="Date")
        pd.DataFrame(adjusted).sort_index().to_excel(
            writer, sheet_name="AdjClose", index_label="Date"
        )
        dividend_table.to_excel(writer, sheet_name="Dividends")
        split_table.to_excel(writer, sheet_name="Splits", index=False)
        pd.DataFrame(shares, columns=["Ticker", "AsOf", "SharesOutstanding"]).to_excel(
            writer, sheet_name="Shares", index=False
        )
        factors.to_excel(writer, sheet_name="Factors")

    print(f"\nSaved: {output}")
    print(f"Price series: {len(close)} of {len(symbols)}; factor days: {len(factors)}")
    print("Missing: " + (", ".join(failures) if failures else "none"))


if __name__ == "__main__":
    main()
