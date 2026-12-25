from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MultipleLocator, PercentFormatter
from openpyxl.styles import Alignment, Font, PatternFill
from scipy.optimize import minimize
from scipy.stats import gaussian_kde, jarque_bera, norm
from sklearn.covariance import ShrunkCovariance, ledoit_wolf
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.regression.rolling import RollingOLS

DATA_FOLDER = Path(__file__).resolve().parent / "data"
TRADING_DAYS = 252


SECTORS = {
    "AAPL": "Information Technology",
    "MSFT": "Information Technology",
    "CSCO": "Information Technology",
    "CRM": "Information Technology",
    "IBM": "Information Technology",
    "INTC": "Information Technology",
    "NVDA": "Information Technology",
    "JNJ": "Health Care",
    "MRK": "Health Care",
    "AMGN": "Health Care",
    "UNH": "Health Care",
    "AXP": "Financials",
    "GS": "Financials",
    "JPM": "Financials",
    "TRV": "Financials",
    "V": "Financials",
    "KO": "Consumer Staples",
    "PG": "Consumer Staples",
    "WMT": "Consumer Staples",
    "AMZN": "Consumer Discretionary",
    "HD": "Consumer Discretionary",
    "MCD": "Consumer Discretionary",
    "NKE": "Consumer Discretionary",
    "BA": "Industrials",
    "CAT": "Industrials",
    "HON": "Industrials",
    "MMM": "Industrials",
    "DIS": "Communication Services",
    "VZ": "Communication Services",
    "CVX": "Energy",
    "DOW": "Materials",
    "SHW": "Materials",
}

SECTOR_BANDS = {
    "Information Technology": (0.25, 0.35),
    "Financials": (0.15, 0.25),
    "Health Care": (0.08, 0.12),
    "Consumer Staples": (0.08, 0.12),
    "Consumer Discretionary": (0.08, 0.12),
    "Industrials": (0.08, 0.12),
    "Communication Services": (0.03, 0.07),
    "Energy": (0.02, 0.05),
    "Materials": (0.01, 0.03),
}

FUND = "#2550a6"
DJIA = "#8a93a3"
MARKET = "#2a9d8f"
NAVY = "#0b1a52"
SKY = "#5fa3e0"
LOSS = "#a9b2c3"
RED = "#b4584f"
BAND = "#dfe5f2"
PALE = "#c6cfe2"
INK, MUTED, GRID = "#1b1f2a", "#646b7a", "#e4e7ee"

DIVERGING = LinearSegmentedColormap.from_list("diverging", [RED, "#f6f6f7", FUND])
SEQUENTIAL = LinearSegmentedColormap.from_list("sequential", ["#f5f7fb", "#8fa6d3", FUND])
SECTOR_ORDER = [
    "Information Technology",
    "Financials",
    "Health Care",
    "Consumer Staples",
    "Consumer Discretionary",
    "Industrials",
    "Communication Services",
    "Energy",
    "Materials",
]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Poppins", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.edgecolor": "#c3c8d4",
        "axes.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.unicode_minus": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
        "svg.fonttype": "path",
    }
)


@dataclass(frozen=True)
class FundConfig:
    initial_capital: float = 50_000_000.0
    estimation_start: str = "2018-10-01"
    decision_date: str = "2024-09-30"
    inception_date: str = "2024-10-01"
    end_date: str = "2025-11-20"
    max_weight: float = 0.10
    n_holdings: int = 12
    tau: float = 0.05
    view_confidence: float = 0.50
    drift_threshold: float = 0.05
    cost_rate: float = 0.0020
    cash_weight: float = 0.05
    futures_multiplier: float = 5.0
    n_simulations: int = 10_000
    seed: int = 42
    index_change_date: str = "2024-11-07"
    index_replacements: dict = field(default_factory=lambda: {"INTC": "NVDA", "DOW": "SHW"})
    spin_off_date: str = "2025-10-30"
    sector_bands: dict = field(default_factory=lambda: dict(SECTOR_BANDS))


@dataclass
class MarketData:
    close: pd.DataFrame
    adjusted: pd.DataFrame
    traded: pd.DataFrame
    dividends: pd.DataFrame
    shares: pd.Series

    @property
    def total_returns(self) -> pd.DataFrame:
        return self.adjusted.pct_change(fill_method=None)


def load_market_data(path: str | Path) -> MarketData:
    sheets = pd.read_excel(path, sheet_name=None)
    close = sheets["Close"].set_index("Date").sort_index().astype(float)
    adjusted = sheets["AdjClose"].set_index("Date").sort_index().astype(float)
    dividends = sheets["Dividends"].set_index("Date").reindex(close.index).fillna(0.0).astype(float)
    close["^IRX"] = close["^IRX"].ffill()

    factor = pd.DataFrame(1.0, index=close.index, columns=close.columns)
    for split in sheets["Splits"].itertuples():
        if split.Ticker in factor and split.Ratio > 0:
            factor.loc[factor.index < split.Date, split.Ticker] *= split.Ratio

    return MarketData(
        close=close,
        adjusted=adjusted,
        traded=close * factor,
        dividends=dividends.reindex(columns=close.columns, fill_value=0.0) * factor,
        shares=sheets["Shares"].set_index("Ticker")["SharesOutstanding"].astype(float),
    )


def load_target_prices(path: str | Path) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name="Tickers", index_col=0)


def load_published_targets(path: str | Path) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name="Published Targets", index_col=0)


def load_factors(path: str | Path) -> pd.DataFrame:
    factors = pd.read_excel(path, sheet_name="Factor")
    factors = factors.rename(columns={factors.columns[0]: "Date"})
    factors["Date"] = pd.to_datetime(factors["Date"].astype(int).astype(str), format="%Y%m%d")
    return factors.set_index("Date")[["Mkt-RF", "SMB", "HML", "RF"]].astype(float) / 100.0


def data_quality(data: MarketData, tickers: list[str]) -> pd.DataFrame:
    prices = data.adjusted[tickers]
    returns = prices.pct_change(fill_method=None)
    first = prices.apply(pd.Series.first_valid_index)
    return pd.DataFrame(
        {
            "Sector": pd.Series(SECTORS)[tickers],
            "First Date": first.dt.date,
            "Observations": prices.count(),
            "Missing After Listing": [int(prices[t].loc[first[t] :].isna().sum()) for t in tickers],
            "Largest Daily Fall": returns.min(),
            "Largest Daily Rise": returns.max(),
        }
    )


def index_members(date: str | pd.Timestamp, config: FundConfig) -> list[str]:
    entrants = set(config.index_replacements.values())
    members = [ticker for ticker in SECTORS if ticker not in entrants]
    if pd.Timestamp(date) >= pd.Timestamp(config.index_change_date):
        members = [config.index_replacements.get(ticker, ticker) for ticker in members]
    return sorted(members)


def implied_divisor(data: MarketData, config: FundConfig) -> pd.Series:
    dates = data.traded.loc["2024-04-01" : config.end_date].index
    change = pd.Timestamp(config.index_change_date)
    before = data.traded.loc[dates, index_members(config.decision_date, config)].sum(axis=1)
    after = data.traded.loc[dates, index_members(config.end_date, config)].sum(axis=1)
    return before.where(dates <= change, after) / data.close.loc[dates, "^DJI"]


def djia_total_return(data: MarketData, config: FundConfig) -> pd.Series:
    divisor = implied_divisor(data, config)
    change = pd.Timestamp(config.index_change_date)
    dates = divisor.index
    before = data.dividends.loc[dates, index_members(config.decision_date, config)].sum(axis=1)
    after = data.dividends.loc[dates, index_members(config.end_date, config)].sum(axis=1)
    index_dividend = before.where(dates <= change, after) / divisor
    level = data.close.loc[dates, "^DJI"]
    return ((level + index_dividend) / level.shift(1) - 1).dropna().rename("DJIA")


def daily_risk_free(data: MarketData) -> pd.Series:
    return (bond_equivalent_yield(data.close["^IRX"]).shift(1) / TRADING_DAYS).rename("RF")


def bond_equivalent_yield(discount_percent):
    discount = discount_percent / 100.0
    return 365 * discount / (360 - 91 * discount)


def drawdown(returns: pd.Series) -> pd.Series:
    wealth = (1 + returns).cumprod()
    return wealth / wealth.cummax().clip(lower=1.0) - 1


def performance_summary(returns: pd.Series, risk_free: pd.Series) -> pd.Series:
    returns = returns.dropna()
    excess = returns - risk_free.reindex(returns.index)
    total = (1 + returns).prod() - 1
    volatility = returns.std() * np.sqrt(TRADING_DAYS)
    return pd.Series(
        {
            "Total Return": total,
            "CAGR": (1 + total) ** (TRADING_DAYS / len(returns)) - 1,
            "Volatility": volatility,
            "Sharpe Ratio": excess.mean() * TRADING_DAYS / volatility,
            "Max Drawdown": drawdown(returns).min(),
        }
    )


def distribution_statistics(returns: pd.DataFrame) -> pd.DataFrame:
    annual_return = (1 + returns).prod() ** (TRADING_DAYS / returns.count()) - 1
    return pd.DataFrame(
        {
            "Annual Return": annual_return,
            "Annual Volatility": returns.std() * np.sqrt(TRADING_DAYS),
            "Skewness": returns.skew(),
            "Excess Kurtosis": returns.kurt(),
            "Daily VaR (95%)": -returns.quantile(0.05),
            "Normality p-value": [jarque_bera(returns[t].dropna()).pvalue for t in returns],
        }
    )


def periodic_returns(returns: pd.DataFrame | pd.Series, frequency: str) -> pd.DataFrame | pd.Series:
    return (1 + returns).resample(frequency).prod(min_count=1) - 1


def rolling_statistics(returns: pd.Series, benchmark: pd.Series, window: int = 60) -> pd.DataFrame:
    frame = pd.concat([returns, benchmark], axis=1, join="inner").dropna()
    fund, index = frame.iloc[:, 0], frame.iloc[:, 1]
    return pd.DataFrame(
        {
            "Fund Volatility": fund.rolling(window).std() * np.sqrt(TRADING_DAYS),
            "Benchmark Volatility": index.rolling(window).std() * np.sqrt(TRADING_DAYS),
            "Beta": fund.rolling(window).cov(index) / index.rolling(window).var(),
            "Tracking Error": (fund - index).rolling(window).std() * np.sqrt(TRADING_DAYS),
        }
    ).dropna()


def average_correlation(returns: pd.DataFrame, window: int = 60) -> pd.Series:
    clean = returns.dropna()
    n = clean.shape[1]
    values = {
        clean.index[end - 1]: (np.corrcoef(clean.values[end - window : end].T).sum() - n)
        / (n * (n - 1))
        for end in range(window, len(clean) + 1, 5)
    }
    return pd.Series(values, name="Average correlation")


def relative_statistics(
    returns: pd.Series, benchmark: pd.Series, risk_free: pd.Series
) -> pd.Series:
    frame = pd.concat([returns, benchmark, risk_free], axis=1, join="inner").dropna()
    frame.columns = ["fund", "benchmark", "rf"]
    model = sm.OLS(
        frame["fund"] - frame["rf"], sm.add_constant(frame["benchmark"] - frame["rf"])
    ).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    active = frame["fund"] - frame["benchmark"]
    tracking_error = active.std() * np.sqrt(TRADING_DAYS)
    return pd.Series(
        {
            "Beta": model.params.iloc[1],
            "Correlation": frame["fund"].corr(frame["benchmark"]),
            "Jensen's Alpha": model.params.iloc[0] * TRADING_DAYS,
            "Alpha t-stat": model.tvalues.iloc[0],
            "Tracking Error": tracking_error,
            "Information Ratio": active.mean() * TRADING_DAYS / tracking_error,
        }
    )


def ledoit_wolf_covariance(returns: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    clean = returns.dropna()
    matrix, shrinkage = ledoit_wolf(clean.values)
    frame = pd.DataFrame(matrix, index=clean.columns, columns=clean.columns)
    return frame * TRADING_DAYS, float(shrinkage)


def shrinkage_gain(
    returns: pd.DataFrame, candidates: np.ndarray, folds: int = 5
) -> tuple[pd.Series, float]:
    values = returns.dropna().values
    curve, automatic = [], []
    for train, test in TimeSeriesSplit(n_splits=folds).split(values):

        def score(intensity, train=train, test=test):
            return ShrunkCovariance(shrinkage=intensity).fit(values[train]).score(values[test])

        base = score(0.0)
        curve.append([score(intensity) - base for intensity in candidates])
        automatic.append(score(ledoit_wolf(values[train])[1]) - base)
    return pd.Series(np.mean(curve, axis=0), index=candidates), float(np.mean(automatic))


def stability_by_history(returns: pd.DataFrame, lengths) -> pd.DataFrame:
    clean = returns.dropna()
    rows = {}
    for length in lengths:
        window = clean.tail(length)
        rows[length] = {
            "Sample": np.linalg.cond(window.cov()),
            "Ledoit-Wolf": np.linalg.cond(ledoit_wolf_covariance(window)[0]),
        }
    return pd.DataFrame(rows).T


def constant_correlation_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    correlation = returns.corr().values
    n = len(correlation)
    average = (correlation.sum() - n) / (n * (n - 1))
    target = np.full((n, n), average)
    np.fill_diagonal(target, 1.0)
    volatility = returns.std().values
    return pd.DataFrame(
        target * np.outer(volatility, volatility), index=returns.columns, columns=returns.columns
    )


def ewma_covariance(returns: pd.DataFrame, decay: float = 0.94) -> pd.DataFrame:
    weights = decay ** np.arange(len(returns) - 1, -1, -1)
    weights /= weights.sum()
    values = returns.values
    return pd.DataFrame(
        (values * weights[:, None]).T @ values, index=returns.columns, columns=returns.columns
    )


def minimum_variance_weights(covariance: pd.DataFrame) -> pd.Series:
    n = len(covariance)
    scaled = covariance.values / np.trace(covariance.values) * n
    result = minimize(
        lambda w: w @ scaled @ w,
        np.full(n, 1 / n),
        jac=lambda w: 2 * scaled @ w,
        bounds=[(0, 1)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)},
        method="SLSQP",
    )
    return pd.Series(result.x, index=covariance.columns)


def compare_covariance_estimators(
    returns: pd.DataFrame, window: int = 60, holding: int = 21
) -> pd.Series:
    estimators = {
        "Equal weight": None,
        "Sample": lambda r: r.cov(),
        "Constant correlation": constant_correlation_covariance,
        "EWMA": ewma_covariance,
        "Ledoit-Wolf": lambda r: ledoit_wolf_covariance(r)[0],
    }
    returns = returns.dropna()
    realized = {name: [] for name in estimators}
    for start in range(window, len(returns), holding):
        history = returns.iloc[start - window : start]
        future = returns.iloc[start : start + holding]
        for name, estimator in estimators.items():
            if estimator is None:
                weights = pd.Series(1 / returns.shape[1], index=returns.columns)
            else:
                weights = minimum_variance_weights(estimator(history))
            realized[name].append(future @ weights)
    return pd.Series(
        {name: pd.concat(parts).std() * np.sqrt(TRADING_DAYS) for name, parts in realized.items()},
        name="Realized volatility",
    )


@dataclass
class BlackLittermanResult:
    prior: pd.Series
    views: pd.Series
    posterior: pd.Series
    covariance: pd.DataFrame
    posterior_covariance: pd.DataFrame
    risk_aversion: float
    risk_free: float
    shrinkage: float


def implied_views(
    targets: pd.Series, data: MarketData, tickers: list[str], decision_date: str
) -> pd.Series:
    date = pd.Timestamp(decision_date)
    price = data.traded.loc[date, tickers]
    year = data.dividends.loc[date - pd.DateOffset(years=1) + pd.Timedelta(days=1) : date, tickers]
    return (targets.reindex(tickers) / price - 1 + year.sum() / price).dropna().rename("View")


def black_litterman(
    covariance: pd.DataFrame,
    market_caps: pd.Series,
    views: pd.Series,
    risk_aversion: float,
    risk_free: float,
    tau: float,
    confidence: float,
    shrinkage: float = np.nan,
) -> BlackLittermanResult:
    tickers = list(covariance.columns)
    sigma = covariance.values
    market_weights = (market_caps[tickers] / market_caps[tickers].sum()).values
    prior = risk_aversion * sigma @ market_weights + risk_free

    if confidence <= 0 or views.empty:
        posterior, uncertainty = prior, tau * sigma
    else:
        picks = np.eye(len(tickers))[[tickers.index(ticker) for ticker in views.index]]
        scaled = tau * sigma
        omega = np.diag(np.diag(picks @ scaled @ picks.T)) * (1 - confidence) / confidence
        gain = scaled @ picks.T @ np.linalg.inv(picks @ scaled @ picks.T + omega)
        posterior = prior + gain @ (views.values - picks @ prior)
        uncertainty = scaled - gain @ picks @ scaled

    return BlackLittermanResult(
        prior=pd.Series(prior, index=tickers, name="Prior"),
        views=views,
        posterior=pd.Series(posterior, index=tickers, name="Posterior"),
        covariance=covariance,
        posterior_covariance=pd.DataFrame(sigma + uncertainty, index=tickers, columns=tickers),
        risk_aversion=risk_aversion,
        risk_free=risk_free,
        shrinkage=shrinkage,
    )


def build_expected_returns(
    data: MarketData, targets: pd.Series, config: FundConfig
) -> BlackLittermanResult:
    tickers = index_members(config.decision_date, config)
    decision = pd.Timestamp(config.decision_date)
    history = data.total_returns.loc[config.estimation_start : decision, tickers]
    covariance, shrinkage = ledoit_wolf_covariance(history)

    market = data.total_returns.loc[:decision, "DIA"].dropna()
    premium = (market - daily_risk_free(data).reindex(market.index)).mean() * TRADING_DAYS
    market_caps = data.traded.loc[decision, tickers] * data.shares[tickers]
    market_weights = market_caps / market_caps.sum()
    risk_aversion = premium / (market_weights @ covariance @ market_weights)

    return black_litterman(
        covariance=covariance,
        market_caps=market_caps,
        views=implied_views(targets, data, tickers, config.decision_date),
        risk_aversion=risk_aversion,
        risk_free=float(bond_equivalent_yield(data.close.loc[decision, "^IRX"])),
        tau=config.tau,
        confidence=config.view_confidence,
        shrinkage=shrinkage,
    )


def max_sharpe_weights(
    expected: pd.Series, covariance: pd.DataFrame, risk_free: float, config: FundConfig
) -> tuple[pd.Series, float] | None:
    tickers = list(expected.index)
    n = len(tickers)
    excess = (expected - risk_free).values
    sigma = covariance.loc[tickers, tickers].values
    membership = {
        sector: np.array([SECTORS[ticker] == sector for ticker in tickers], dtype=float)
        for sector in config.sector_bands
    }

    rows = [config.max_weight - np.eye(n)[i] for i in range(n)]
    start_low, start_high = 0.0, 0.0
    for sector, (low, high) in config.sector_bands.items():
        count = membership[sector].sum()
        if count * config.max_weight < low:
            return None
        start_low += low
        start_high += min(high, count * config.max_weight)
        rows.append(membership[sector] - low)
        rows.append(high - membership[sector])
    if start_low > 1 or start_high < 1:
        return None
    inequality = np.array(rows)

    share = (1 - start_low) / (start_high - start_low) if start_high > start_low else 0.0
    start = np.zeros(n)
    for sector, (low, high) in config.sector_bands.items():
        member = membership[sector]
        ceiling = min(high, member.sum() * config.max_weight)
        start += member / member.sum() * (low + share * (ceiling - low))
    if excess @ start <= 0:
        return None
    start = start / (excess @ start)

    result = minimize(
        lambda y: y @ sigma @ y,
        start,
        jac=lambda y: 2 * sigma @ y,
        bounds=[(0, None)] * n,
        constraints=[
            {"type": "eq", "fun": lambda y: excess @ y - 1, "jac": lambda y: excess},
            {"type": "ineq", "fun": lambda y: inequality @ y, "jac": lambda y: inequality},
        ],
        method="SLSQP",
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not result.success:
        return None
    weights = pd.Series(result.x / result.x.sum(), index=tickers).clip(lower=0)
    weights /= weights.sum()
    sharpe = (weights @ expected - risk_free) / np.sqrt(weights @ sigma @ weights)
    return weights, float(sharpe)


def efficient_frontier(
    model: BlackLittermanResult, config: FundConfig, points: int = 25
) -> pd.DataFrame:
    tickers = list(model.posterior.index)
    expected = model.posterior.values
    sigma = model.posterior_covariance.values
    base = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    for sector, (low, high) in config.sector_bands.items():
        member = np.array([SECTORS[ticker] == sector for ticker in tickers], dtype=float)
        base.append({"type": "ineq", "fun": lambda w, m=member, b=low: m @ w - b})
        base.append({"type": "ineq", "fun": lambda w, m=member, b=high: b - m @ w})
    bounds = [(0, config.max_weight)] * len(tickers)
    start = np.full(len(tickers), 1 / len(tickers))

    def solve(objective, extra=()):
        return minimize(
            objective,
            start,
            bounds=bounds,
            constraints=[*base, *extra],
            method="SLSQP",
            options={"maxiter": 500, "ftol": 1e-10},
        ).x

    lowest = solve(lambda w: w @ sigma @ w * 100) @ expected
    highest = solve(lambda w: -expected @ w) @ expected
    rows = []
    for target in np.linspace(lowest, highest, points):
        condition = {"type": "eq", "fun": lambda w, t=target: (expected @ w - t) * 10}
        weights = solve(lambda w: w @ sigma @ w * 100, [condition])
        rows.append((np.sqrt(weights @ sigma @ weights), weights @ expected))
    return pd.DataFrame(rows, columns=["Volatility", "Expected Return"])


def select_portfolio(model: BlackLittermanResult, config: FundConfig) -> pd.Series:
    def solve(names):
        names = sorted(names)
        return max_sharpe_weights(
            model.posterior[names], model.posterior_covariance, model.risk_free, config
        )

    selected = list(model.posterior.index)
    best = solve(selected)
    if best is None:
        raise ValueError("The constraints cannot be met by the investment universe.")

    while len(selected) > config.n_holdings:
        trials = []
        for ticker in selected:
            outcome = solve([name for name in selected if name != ticker])
            if outcome is not None:
                trials.append((outcome[1], ticker, outcome))
        if not trials:
            raise ValueError(f"No feasible portfolio with {config.n_holdings} holdings.")
        _, dropped, best = max(trials, key=lambda trial: trial[0])
        selected.remove(dropped)

    improved = True
    while improved:
        improved = False
        for outgoing in list(selected):
            for incoming in model.posterior.index.difference(selected):
                trial = [name for name in selected if name != outgoing] + [incoming]
                outcome = solve(trial)
                if outcome is not None and outcome[1] > best[1] + 1e-9:
                    selected, best, improved = trial, outcome, True
                    break
            if improved:
                break

    return best[0].sort_values(ascending=False).rename("Weight")


def ex_ante_statistics(weights: pd.Series, model: BlackLittermanResult) -> pd.Series:
    expected = weights @ model.posterior[weights.index]
    covariance = model.posterior_covariance.loc[weights.index, weights.index]
    volatility = np.sqrt(weights @ covariance @ weights)
    return pd.Series(
        {
            "Expected Return": expected,
            "Volatility": volatility,
            "Sharpe Ratio": (expected - model.risk_free) / volatility,
        }
    )


def risk_contributions(weights: pd.Series, covariance: pd.DataFrame) -> pd.DataFrame:
    sigma = covariance.loc[weights.index, weights.index]
    share = weights * (sigma @ weights) / (weights @ sigma @ weights)
    return pd.DataFrame({"Weight": weights, "Risk": share})


def constraint_report(weights: pd.Series, config: FundConfig) -> pd.DataFrame:
    totals = weights.groupby(SECTORS).sum()
    report = pd.DataFrame(config.sector_bands, index=["Minimum", "Maximum"]).T
    report.insert(1, "Weight", totals.reindex(report.index).fillna(0.0))
    report["Within band"] = (report["Weight"] >= report["Minimum"] - 1e-6) & (
        report["Weight"] <= report["Maximum"] + 1e-6
    )
    return report


@dataclass
class BacktestResult:
    nav: pd.Series
    returns: pd.Series
    weights: pd.DataFrame
    profit: pd.Series
    costs: float
    rebalances: list


def backtest_active(
    weights: pd.Series, data: MarketData, config: FundConfig, replace_deleted: bool = True
) -> BacktestResult:
    asset_returns = data.total_returns.loc[config.inception_date : config.end_date].iloc[1:]
    start = pd.Timestamp(config.inception_date)
    change = pd.Timestamp(config.index_change_date)
    names = list(weights.index)
    if replace_deleted:
        names += [
            new
            for old, new in config.index_replacements.items()
            if old in weights.index and new not in names
        ]
    target = weights.reindex(names).fillna(0.0)

    value = target * config.initial_capital / (1 + config.cost_rate)
    costs = config.initial_capital - value.sum()
    profit = pd.Series(0.0, index=names)
    nav, daily, opening, rebalances = {start: config.initial_capital}, {}, {}, []
    previous, pending = config.initial_capital, False

    for date, row in asset_returns[names].iterrows():
        opening[date] = value / value.sum()
        gain = value * row
        value = value + gain
        profit += gain
        traded = 0.0

        if replace_deleted and date == change:
            for old, new in config.index_replacements.items():
                if old in names and target[old] > 0:
                    traded += 2 * value[old]
                    value[new] += value[old]
                    target[new] += target[old]
                    value[old] = target[old] = 0.0
        if pending:
            goal = target * value.sum()
            traded += (goal - value).abs().sum()
            value = goal
            rebalances.append(date)

        cost = traded * config.cost_rate
        if cost:
            value *= 1 - cost / value.sum()
            costs += cost
        pending = bool((value / value.sum() - target).abs().max() > config.drift_threshold)
        nav[date] = value.sum()
        daily[date] = nav[date] / previous - 1
        previous = nav[date]

    return BacktestResult(
        nav=pd.Series(nav, name="NAV"),
        returns=pd.Series(daily, name="Active Fund"),
        weights=pd.DataFrame(opening).T,
        profit=profit,
        costs=costs,
        rebalances=rebalances,
    )


def capture_ratios(returns: pd.Series, benchmark: pd.Series) -> pd.Series:
    rising, falling = benchmark > 0, benchmark < 0

    def average(series, days):
        return (1 + series[days]).prod() ** (1 / days.sum()) - 1

    return pd.Series(
        {
            "Upside Capture": average(returns, rising) / average(benchmark, rising),
            "Downside Capture": average(returns, falling) / average(benchmark, falling),
        }
    )


def security_attribution(
    result: BacktestResult, weights: pd.Series, data: MarketData, config: FundConfig
) -> pd.DataFrame:
    prices = data.adjusted.loc[config.inception_date : config.end_date]
    change = config.index_change_date
    rows = []
    for ticker in result.profit.index:
        first, last = prices.index[0], prices.index[-1]
        replaced = ticker in config.index_replacements and ticker in weights.index
        if replaced and result.weights[ticker].iloc[-1] == 0:
            last = pd.Timestamp(change)
        if ticker not in weights.index:
            first = pd.Timestamp(change)
        rows.append(
            {
                "Ticker": ticker,
                "Sector": SECTORS[ticker],
                "Initial Weight": weights.get(ticker, 0.0),
                "Held From": first,
                "Held To": last,
                "Return While Held": prices.loc[last, ticker] / prices.loc[first, ticker] - 1,
                "Contribution": result.profit[ticker] / config.initial_capital,
            }
        )
    return pd.DataFrame(rows).set_index("Ticker").sort_values("Contribution", ascending=False)


def trade_results(
    securities: pd.DataFrame, data: MarketData, targets: pd.Series, config: FundConfig
) -> pd.DataFrame:
    table = securities[["Sector", "Initial Weight"]].copy()
    table["Entry Price"] = [data.traded.loc[r["Held From"], t] for t, r in securities.iterrows()]
    table["Exit Price"] = [data.traded.loc[r["Held To"], t] for t, r in securities.iterrows()]
    held = securities["Held To"] == pd.Timestamp(config.end_date)
    original = securities["Initial Weight"] > 0
    table["Target"] = targets.reindex(table.index).where(held & original)
    table["Price vs Target"] = table["Exit Price"] / table["Target"] - 1
    table["Return"] = securities["Return While Held"]
    table["Profit (USD)"] = securities["Contribution"] * config.initial_capital
    table["Contribution"] = securities["Contribution"]
    return table


def brinson_attribution(
    fund_weights: pd.DataFrame,
    benchmark_weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
) -> pd.DataFrame:
    dates = fund_weights.index.intersection(benchmark_weights.index)
    allocation, selection = [], []
    fund_total, benchmark_total = [], []
    for date in dates:
        returns = asset_returns.loc[date]
        fund, bench = fund_weights.loc[date].dropna(), benchmark_weights.loc[date].dropna()
        fund_sector, bench_sector = fund.groupby(SECTORS).sum(), bench.groupby(SECTORS).sum()
        fund_part = (fund * returns[fund.index]).groupby(SECTORS).sum()
        bench_part = (bench * returns[bench.index]).groupby(SECTORS).sum()
        sectors = bench_sector.index.union(fund_sector.index)
        fund_sector, bench_sector = (
            series.reindex(sectors).fillna(0.0) for series in (fund_sector, bench_sector)
        )
        fund_part, bench_part = (
            series.reindex(sectors).fillna(0.0) for series in (fund_part, bench_part)
        )
        bench_return = (bench_part / bench_sector.where(bench_sector > 0)).fillna(0.0)
        total = bench_part.sum()
        allocation.append((fund_sector - bench_sector) * (bench_return - total))
        selection.append(fund_part - fund_sector * bench_return)
        fund_total.append(fund_part.sum())
        benchmark_total.append(total)

    fund_total, benchmark_total = np.array(fund_total), np.array(benchmark_total)
    difference = fund_total - benchmark_total
    safe = np.where(np.abs(difference) < 1e-12, 1.0, difference)
    daily_factor = np.where(
        np.abs(difference) < 1e-12,
        1 / (1 + fund_total),
        (np.log1p(fund_total) - np.log1p(benchmark_total)) / safe,
    )
    fund_growth, bench_growth = np.prod(1 + fund_total) - 1, np.prod(1 + benchmark_total) - 1
    total_factor = (np.log1p(fund_growth) - np.log1p(bench_growth)) / (fund_growth - bench_growth)
    link = pd.Series(daily_factor / total_factor, index=dates)
    table = pd.DataFrame(
        {
            "Allocation": pd.DataFrame(allocation, index=dates).fillna(0.0).mul(link, axis=0).sum(),
            "Selection": pd.DataFrame(selection, index=dates).fillna(0.0).mul(link, axis=0).sum(),
        }
    )
    table = table.where(table.abs() > 1e-12, 0.0)
    table["Total"] = table.sum(axis=1)
    return table.sort_values("Total", ascending=False)


def lead_by_period(
    fund_weights: pd.DataFrame,
    benchmark_weights: pd.DataFrame,
    returns: pd.DataFrame,
    fund: pd.Series,
    benchmark: pd.Series,
    periods: dict[str, tuple[str, str]],
    count: int = 3,
) -> pd.DataFrame:
    names = benchmark_weights.columns
    held = fund_weights.reindex(columns=names).fillna(0).shift(1)
    effect = (held - benchmark_weights.fillna(0).shift(1)) * returns[names]
    rows = {}
    for label, (start, end) in periods.items():
        ranked = effect.loc[start:end].sum().sort_values(ascending=False) * 100
        gains, offsets = ranked.head(count), ranked.tail(count)[::-1]
        rows[label] = {
            "Active Fund": (1 + fund.loc[start:end]).prod() - 1,
            "DJIA": (1 + benchmark.loc[start:end]).prod() - 1,
            "Main Drivers": ", ".join(f"{t} {v:+.1f}" for t, v in gains.items()),
            "Main Offsets": ", ".join(f"{t} {v:+.1f}" for t, v in offsets.items()),
        }
    table = pd.DataFrame(rows).T.infer_objects()
    table.insert(2, "Difference", table["Active Fund"] - table["DJIA"])
    return table


def historical_portfolio_returns(weights: pd.Series, returns: pd.DataFrame) -> pd.Series:
    panel = returns[weights.index]
    available = panel.notna() * weights
    return (panel.fillna(0.0) * weights).sum(axis=1) / available.sum(axis=1)


def factor_regression(returns: pd.Series, factors: pd.DataFrame, frequency: str = "D"):
    frame = pd.concat([returns.rename("Portfolio"), factors], axis=1, join="inner").dropna()
    if frequency == "ME":
        frame = (1 + frame).resample("ME").prod() - 1
    lags = 3 if frequency == "ME" else 5
    features = sm.add_constant(frame[["Mkt-RF", "SMB", "HML"]])
    return sm.OLS(frame["Portfolio"] - frame["RF"], features).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags}
    )


def rolling_factor_loadings(
    returns: pd.Series, factors: pd.DataFrame, window: int = 60
) -> pd.DataFrame:
    frame = pd.concat([returns.rename("Portfolio"), factors], axis=1, join="inner").dropna()
    target = frame["Portfolio"] - frame["RF"]
    features = sm.add_constant(frame[["Mkt-RF", "SMB", "HML"]])
    return RollingOLS(target, features, window=window).fit().params.dropna().drop(columns="const")


def factor_contributions(model, returns: pd.Series, factors: pd.DataFrame) -> pd.Series:
    names = ["Mkt-RF", "SMB", "HML"]
    means = factors.reindex(returns.index)[names].mean() * TRADING_DAYS
    parts = model.params[names] * means
    parts["Alpha"] = model.params["const"] * TRADING_DAYS
    return parts.rename(index={"Mkt-RF": "Market", "SMB": "Size", "HML": "Value"})


def next_day_signal_test(
    returns: pd.Series, factors: pd.DataFrame, risk_free: pd.Series, cost_rate: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.concat(
        [factors[["Mkt-RF", "SMB", "HML"]].shift(1), returns.rename("Target"), risk_free],
        axis=1,
        join="inner",
    ).dropna()
    split = int(0.8 * len(frame))
    train, test = frame.iloc[:split], frame.iloc[split:]
    features = ["Mkt-RF", "SMB", "HML"]
    model = sm.OLS(train["Target"], sm.add_constant(train[features])).fit()
    forecast = model.predict(sm.add_constant(test[features]))
    invested = (forecast > test["RF"]).astype(float)
    trades = invested.diff().abs().fillna(invested.iloc[0])
    strategy = invested * test["Target"] + (1 - invested) * test["RF"] - trades * cost_rate
    table = pd.DataFrame(
        {
            "Signal strategy": performance_summary(strategy, risk_free),
            "Buy and hold": performance_summary(test["Target"], risk_free),
        }
    )
    table.loc["Out-of-sample R2"] = [
        1
        - ((test["Target"] - forecast) ** 2).sum()
        / ((test["Target"] - train["Target"].mean()) ** 2).sum(),
        np.nan,
    ]
    daily = pd.concat(
        [strategy.rename("Signal strategy"), test["Target"].rename("Buy and hold")], axis=1
    )
    return table, daily


def simulate_fund_paths(
    weights: pd.Series, returns: pd.DataFrame, expected: pd.Series, config: FundConfig
) -> np.ndarray:
    history = returns[weights.index].dropna()
    correlation = ledoit_wolf_covariance((history - history.mean()) / history.std())[0]
    scale = np.sqrt(np.diag(correlation))
    cholesky = np.linalg.cholesky(correlation.values / np.outer(scale, scale))
    probabilities = np.linspace(1e-5, 1 - 1e-5, 4001)
    quantiles = []
    for ticker in weights.index:
        sample = history[ticker].values
        margin = 4 * sample.std()
        grid = np.linspace(max(sample.min() - margin, -0.99), sample.max() + margin, 4000)
        cdf = np.cumsum(gaussian_kde(sample)(grid))
        curve = np.interp(probabilities, cdf / cdf[-1], grid)
        curve = curve - np.trapezoid(curve, probabilities) + expected[ticker] / TRADING_DAYS
        quantiles.append(curve)

    rng = np.random.default_rng(config.seed)
    allocation = weights.values * config.initial_capital
    paths, batch = [], 500
    for _ in range(config.n_simulations // batch):
        draws = rng.standard_normal((batch * TRADING_DAYS, len(weights))) @ cholesky.T
        uniform = norm.cdf(draws)
        value = np.zeros((batch, TRADING_DAYS))
        for i, curve in enumerate(quantiles):
            simulated = np.interp(uniform[:, i], probabilities, curve)
            value += allocation[i] * np.cumprod(1 + simulated.reshape(batch, TRADING_DAYS), axis=1)
        paths.append(value)
    paths = np.concatenate(paths)
    return np.column_stack([np.full(len(paths), config.initial_capital), paths])


def tail_risk(ending_values: np.ndarray, capital: float) -> pd.DataFrame:
    rows = {}
    for level in (0.95, 0.99):
        threshold = np.quantile(ending_values, 1 - level)
        rows[f"{level:.0%}"] = {
            "Ending Value": threshold,
            "VaR": capital - threshold,
            "Expected Shortfall": capital - ending_values[ending_values <= threshold].mean(),
        }
    return pd.DataFrame(rows).T


def historical_one_year_values(returns: pd.Series, capital: float) -> np.ndarray:
    growth = np.log1p(returns).rolling(TRADING_DAYS).sum().dropna()
    return capital * np.exp(growth.values)


SCENARIOS = {
    "Bullish": ("2020-01-01", "2021-12-31"),
    "Bearish": ("2007-01-01", "2009-12-31"),
    "Stable": ("2010-01-01", "2014-12-31"),
}


def scenario_analysis(
    weights: pd.Series, data: MarketData, risk_free: pd.Series, config: FundConfig
) -> pd.DataFrame:
    rows = []
    for name, (start, end) in SCENARIOS.items():
        window = data.total_returns.loc[start:end]
        funds = {
            "Active Fund": historical_portfolio_returns(weights, window),
            "Passive Fund": window["DIA"],
        }
        for fund, returns in funds.items():
            summary = performance_summary(returns, risk_free)
            rows.append(
                {
                    "Scenario": name,
                    "Period": f"{start[:4]}-{end[:4]}",
                    "Fund": fund,
                    "Annualized Return": summary["CAGR"],
                    "Total Return": summary["Total Return"],
                    "Max Drawdown": summary["Max Drawdown"],
                    "Final Wealth": config.initial_capital * (1 + summary["Total Return"]),
                }
            )
    return pd.DataFrame(rows)


@dataclass
class PassiveResult:
    returns: pd.DataFrame
    weights: pd.DataFrame
    holdings: pd.Series
    contribution: pd.Series
    contracts: pd.Series
    contract_value: float
    costs: float


def simulate_passive_fund(
    data: MarketData, benchmark: pd.Series, risk_free: pd.Series, config: FundConfig
) -> PassiveResult:
    returns = data.total_returns.loc[config.inception_date : config.end_date].iloc[1:]
    change, spin_off = pd.Timestamp(config.index_change_date), pd.Timestamp(config.spin_off_date)
    start = pd.Timestamp(config.inception_date)

    def price_weights(date):
        prices = data.traded.loc[date, index_members(date, config)]
        return prices / prices.sum()

    equity_capital = config.initial_capital * (1 - config.cash_weight)
    value = price_weights(start) * equity_capital / (1 + config.cost_rate)
    costs = equity_capital - value.sum()
    profit, opening, equity = {}, {}, {start: equity_capital}
    for date, row in returns.iterrows():
        opening[date] = value / value.sum()
        gain = value * row[value.index]
        value = value + gain
        for ticker, amount in gain.items():
            profit[ticker] = profit.get(ticker, 0.0) + amount
        if date in (change, spin_off):
            goal = price_weights(date) * value.sum()
            names = goal.index.union(value.index)
            traded = (goal.reindex(names).fillna(0) - value.reindex(names).fillna(0)).abs().sum()
            cost = traded * config.cost_rate
            costs += cost
            value = goal * (1 - cost / goal.sum())
        equity[date] = value.sum()
    equity = pd.Series(equity)

    cash = config.initial_capital * config.cash_weight
    rf = risk_free.reindex(returns.index)
    cash_value = cash * (1 + rf).cumprod()
    level = data.close["^DJI"].loc[config.inception_date : config.end_date]
    contract_value = level.iloc[0] * config.futures_multiplier
    contracts = pd.Series(
        {
            "Cash equitization (long)": round(cash / contract_value),
            "Beta hedge (short)": -round(equity_capital / contract_value),
        }
    )
    notional = level.shift(1).reindex(returns.index) * config.futures_multiplier
    futures_gain = (notional * (benchmark.reindex(returns.index) - rf)).cumsum()

    base = equity.reindex(returns.index) + cash_value
    versions = {
        "Before futures": base,
        "Cash equitized": base + contracts.iloc[0] * futures_gain,
        "Short hedge": base + contracts.iloc[1] * futures_gain,
    }
    nav = pd.DataFrame(versions)
    nav.loc[start] = config.initial_capital
    nav = nav.sort_index()
    return PassiveResult(
        returns=nav.pct_change().dropna(),
        weights=pd.DataFrame(opening).T,
        holdings=value.sort_values(ascending=False),
        contribution=(pd.Series(profit) / config.initial_capital).sort_values(ascending=False),
        contracts=contracts,
        contract_value=float(contract_value),
        costs=float(costs),
    )


def overlay_payoff(result: PassiveResult, config: FundConfig, risk_free: float) -> pd.DataFrame:
    moves = np.linspace(-0.30, 0.30, 13)
    equity = 1 - config.cash_weight
    futures = result.contracts * result.contract_value / config.initial_capital
    base = equity * moves + config.cash_weight * risk_free
    return pd.DataFrame(
        {
            "No futures": base,
            "Cash equitized": base + futures.iloc[0] * (moves - risk_free),
            "Short hedge": base + futures.iloc[1] * (moves - risk_free),
        },
        index=pd.Index(moves, name="DJIA move"),
    )


def top_holdings(result: PassiveResult, data: MarketData, config: FundConfig, count: int = 10):
    prices = data.adjusted.loc[config.inception_date : config.end_date]
    names = result.holdings.index[:count]
    return pd.DataFrame(
        {
            "Sector": pd.Series(SECTORS)[names],
            "Weight": result.holdings[names] / result.holdings.sum(),
            "Return": prices[names].iloc[-1] / prices[names].iloc[0] - 1,
            "Contribution": result.contribution[names],
        }
    )


def sensitivity_analysis(
    data: MarketData,
    targets: pd.Series,
    published: pd.Series,
    risk_free: pd.Series,
    config: FundConfig,
) -> pd.DataFrame:
    replaced = targets.copy()
    replaced.loc[published.index] = published
    cases = {
        "Base case": (targets, config, True),
        "Market-implied returns only": (targets, replace(config, view_confidence=0.0), True),
        "25% confidence in targets": (targets, replace(config, view_confidence=0.25), True),
        "75% confidence in targets": (targets, replace(config, view_confidence=0.75), True),
        "Published broker targets": (replaced, config, True),
        "15 holdings": (targets, replace(config, n_holdings=15), True),
        "2-point rebalancing band": (targets, replace(config, drift_threshold=0.02), True),
        "No swap after index changes": (targets, config, False),
    }
    base_names, rows = None, {}
    for name, (case_targets, case_config, swap) in cases.items():
        weights = select_portfolio(
            build_expected_returns(data, case_targets, case_config), case_config
        )
        base_names = base_names or set(weights.index)
        result = backtest_active(weights, data, case_config, replace_deleted=swap)
        summary = performance_summary(result.returns, risk_free)
        rows[name] = {
            "Total Return": summary["Total Return"],
            "Sharpe Ratio": summary["Sharpe Ratio"],
            "Max Drawdown": summary["Max Drawdown"],
            "Stocks Replaced": len(base_names - set(weights.index)),
            "Rebalances": len(result.rebalances),
        }
    return pd.DataFrame(rows).T


def random_portfolios(data: MarketData, config: FundConfig, count: int = 5_000) -> pd.Series:
    rng = np.random.default_rng(config.seed)
    members = index_members(config.decision_date, config)
    groups = {s: [t for t in members if SECTORS[t] == s] for s in config.sector_bands}
    counts = {
        s: int(np.ceil(low / config.max_weight)) for s, (low, _) in config.sector_bands.items()
    }
    ceiling = {
        s: min(high, counts[s] * config.max_weight) for s, (_, high) in config.sector_bands.items()
    }
    floor = {s: low for s, (low, _) in config.sector_bands.items()}
    share = (1 - sum(floor.values())) / (sum(ceiling.values()) - sum(floor.values()))
    prices = data.adjusted
    start, change, end = config.inception_date, config.index_change_date, config.end_date
    growth = prices.loc[end] / prices.loc[start]
    for old, new in config.index_replacements.items():
        growth[old] = (
            prices.loc[change, old]
            / prices.loc[start, old]
            * prices.loc[end, new]
            / prices.loc[change, new]
        )
    outcomes = []
    for _ in range(count):
        total = 0.0
        for sector, names in groups.items():
            weight = floor[sector] + share * (ceiling[sector] - floor[sector])
            chosen = rng.choice(names, counts[sector], replace=False)
            total += weight * growth[chosen].mean()
        outcomes.append(total * (1 - config.cost_rate) - 1)
    return pd.Series(outcomes, name="Total Return")


def write_results(path: str | Path, tables: dict[str, pd.DataFrame], formats: dict[str, str]):
    with pd.ExcelWriter(path, engine="openpyxl", datetime_format="yyyy-mm-dd") as writer:
        for sheet, table in tables.items():
            table.to_excel(writer, sheet_name=sheet)
            worksheet = writer.sheets[sheet]
            worksheet.freeze_panes = "B2"
            for cells in worksheet.iter_cols():
                header = str(cells[0].value or "")
                cells[0].font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
                cells[0].fill = PatternFill("solid", fgColor="0B1A52")
                cells[0].alignment = Alignment(wrap_text=True, vertical="center")
                width = len(header)
                for cell in cells[1:]:
                    cell.font = Font(name="Arial", size=10)
                    if isinstance(cell.value, float) and header in formats:
                        cell.number_format = formats[header]
                    if not isinstance(cell.value, float):
                        width = max(width, len(str(cell.value or "")))
                worksheet.column_dimensions[cells[0].column_letter].width = (
                    min(max(width, 12), 70) + 2
                )


def save(fig, folder: Path, name: str, formats=("png",)):
    folder.mkdir(parents=True, exist_ok=True)
    for extension in formats:
        fig.savefig(folder / f"{name}.{extension}", dpi=220, bbox_inches="tight", facecolor="white")
    return fig


def table(frame, percent=(), decimals=2, number=2, total=None, index=True):
    def percentage(value):
        return "" if pd.isna(value) else f"{round(value, decimals + 2) + 0.0:,.{decimals}%}"

    def plain(places):
        return lambda value: "" if pd.isna(value) else f"{round(value, places) + 0.0:,.{places}f}"

    frame = frame.rename_axis(index=None, columns=None)
    numeric = list(frame.select_dtypes("number").columns)
    floats = frame.select_dtypes("float").columns
    styles = {c: plain(0 if frame[c].abs().min() > 1000 else number) for c in floats}
    styles |= {c: percentage for c in percent}
    text = [c for c in frame.columns if c not in numeric]
    line = f"1px solid {GRID}"
    rule = f"1.5px solid {FUND}"
    cell = f"background-color: #ffffff; color: {INK}; padding: 4px 14px; border: none;"
    styled = frame.style.format(styles, na_rep="").set_table_styles(
        [
            {"selector": "", "props": f"border-collapse: collapse; border-bottom: {rule};"},
            {"selector": "th, td", "props": f"{cell} border-bottom: {line}; font-size: 12px;"},
            {"selector": "td", "props": "text-align: right;"},
            {"selector": "th.row_heading", "props": "text-align: left; font-weight: 600;"},
            {
                "selector": "thead th",
                "props": f"color: {FUND}; text-align: right; font-weight: 600;"
                f" border-top: {rule}; border-bottom: {rule};",
            },
            {"selector": "th.index_name, th.blank", "props": "text-align: left;"},
        ]
    )
    styled = styled.set_table_styles(
        {c: [{"selector": "th, td", "props": "text-align: left;"}] for c in text}, overwrite=False
    )
    if total is not None:
        styled = styled.set_properties(
            subset=pd.IndexSlice[[total], :], **{"font-weight": "600", "border-top": rule}
        )
    return styled if index else styled.hide(axis="index")


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.tick_params(length=0)


def _dates(ax):
    narrow = ax.figure.get_figwidth() < 5
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4 if narrow else 2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.margins(x=0.01)


def _end_labels(ax, series: dict, formatter, gap, show_names=True):
    items = sorted(((line.iloc[-1], name) for name, line in series.items()))
    placed = []
    for value, name in items:
        position = value if not placed else max(value, placed[-1] + gap)
        placed.append(position)
        ax.annotate(
            f"{name}  {formatter(value)}" if show_names else formatter(value),
            (series[name].index[-1], position),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            annotation_clip=False,
        )


def cumulative_performance(
    returns: pd.DataFrame, colors: dict, size=(8.2, 3.7), dashed=(), end_names=True
):
    start = returns.index[0] - pd.offsets.BDay(1)
    fig, ax = plt.subplots(figsize=size)
    lines = {}
    for name in returns:
        line = 100 * (1 + returns[name]).cumprod()
        line.loc[start] = 100.0
        lines[name] = line.sort_index()
        width = 2.2 if name == returns.columns[0] else 1.7
        style = "--" if name in dashed else "-"
        ax.plot(lines[name], color=colors[name], label=name, lw=width, ls=style)
    ax.axhline(100, color="#9aa1b1", lw=0.8)
    low, high = ax.get_ylim()
    _end_labels(ax, lines, lambda v: f"{v - 100:+.1f}%", (high - low) * 0.065, end_names)
    ax.set_ylabel("Value of 100 invested")
    ax.legend(loc="upper left", ncols=len(lines))
    ax.set_ylim(low, high + (high - low) * 0.1)
    _grid(ax)
    _dates(ax)
    return fig


def relative_performance(fund: pd.Series, benchmark: pd.Series, size=(8.2, 3.1)):
    relative = (1 + fund).cumprod() / (1 + benchmark).cumprod() - 1
    fig, ax = plt.subplots(figsize=size)
    ax.plot(relative, color=FUND)
    ax.fill_between(relative.index, relative, 0, color=FUND, alpha=0.12, lw=0)
    ax.axhline(0, color="#9aa1b1", lw=0.9)
    ax.annotate(
        f"{relative.iloc[-1]:+.1%}",
        (relative.index[-1], relative.iloc[-1]),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        fontsize=9,
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylabel("Fund ahead of DJIA")
    _grid(ax)
    _dates(ax)
    return fig


def drawdowns(series: dict, colors: dict, size=(8.2, 3.2), dashed=()):
    fig, ax = plt.subplots(figsize=size)
    for i, (name, line) in enumerate(series.items()):
        ax.plot(
            line,
            color=colors[name],
            label=f"{name} (worst {line.min():.1%})",
            lw=2.0 if i == 0 else 1.5,
            ls="--" if name in dashed else "-",
        )
        if i == 0:
            ax.fill_between(line.index, line, 0, color=colors[name], alpha=0.12, lw=0)
    first = next(iter(series.values()))
    ax.plot(first.idxmin(), first.min(), "o", ms=6, color=colors[next(iter(series))], mec="white")
    ax.annotate(
        f"{first.idxmin():%d %b %Y}",
        (first.idxmin(), first.min()),
        xytext=(9, -3),
        textcoords="offset points",
        fontsize=8.5,
    )
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylabel("Fall from previous peak")
    ax.legend(loc="lower right")
    _grid(ax)
    _dates(ax)
    return fig


def sector_bands(report: pd.DataFrame, size=(5.4, 3.5)):
    data = report.iloc[::-1]
    y = np.arange(len(data))
    fig, ax = plt.subplots(figsize=size)
    ax.hlines(y, data["Minimum"], data["Maximum"], color=BAND, lw=9, capstyle="round")
    ax.plot(data["Weight"], y, "o", ms=8, color=FUND, mec="white")
    for position, weight, high in zip(y, data["Weight"], data["Maximum"], strict=True):
        ax.text(high + 0.016, position, f"{weight:.0%}", va="center", fontsize=8.5)
    ax.set_yticks(y, data.index)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlim(0, 0.41)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    handles = [
        plt.Line2D([], [], color=BAND, lw=8),
        plt.Line2D([], [], marker="o", ls="", color=FUND),
    ]
    ax.legend(handles, ["Allowed range", "Fund weight"], loc="lower right", fontsize=8.5)
    _grid(ax, "x")
    return fig


def bars(values: pd.Series, size=(4.2, 3.6), decimals=1, signed=False, color=FUND, reference=None):
    data = values.iloc[::-1]
    fig, ax = plt.subplots(figsize=size)
    colors = [LOSS if value < 0 else color for value in data] if signed else color
    ax.barh(range(len(data)), data, color=colors, height=0.66)
    span = data.max() - min(data.min(), 0)
    for i, value in enumerate(data):
        text = f"{value:+.{decimals}%}" if signed else f"{value:.{decimals}%}"
        offset = span * 0.02 * (1 if value >= 0 else -1)
        ax.text(
            value + offset, i, text, va="center", ha="left" if value >= 0 else "right", fontsize=8.5
        )
    ax.set_yticks(range(len(data)), data.index)
    ax.tick_params(axis="y", labelcolor=INK, length=0)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    room = 0.2 * (data.max() - min(data.min(), 0))
    ax.set_xlim(data.min() - room if data.min() < 0 else 0, data.max() + room)
    if reference:
        name, value = reference
        ax.axvline(value, color=DJIA, lw=1.4, ls="--")
        ax.text(value, len(data) - 0.42, name, ha="center", va="bottom", fontsize=8.5)
    if data.min() < 0:
        ax.axvline(0, color="#9aa1b1", lw=0.9)
        ax.spines["left"].set_visible(False)
    return fig


def target_upside(views: pd.Series, holdings: list[str], size=(6.2, 3.1)):
    data = views.sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=size)
    colors = [FUND if ticker in holdings else PALE for ticker in data.index]
    ax.bar(range(len(data)), data, color=colors, width=0.72)
    ax.axhline(data.mean(), color=MUTED, lw=1, ls="--")
    ax.text(
        len(data) - 0.4, data.mean() + 0.006, f"Average {data.mean():.1%}", ha="right", fontsize=8.5
    )
    ax.set_xticks(range(len(data)), data.index, rotation=90, fontsize=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylabel("Implied 12-month return")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (FUND, PALE)]
    ax.legend(
        handles, ["Held by the fund", "Not held"], loc="upper right", bbox_to_anchor=(1, 1.03)
    )
    _grid(ax)
    return fig


def factor_loadings(model, size=(6.6, 2.9)):
    names = ["Mkt-RF", "SMB", "HML"]
    labels = ["Market", "Size (SMB)", "Value (HML)"]
    interval = model.conf_int().loc[names]
    values = model.params[names]
    fig, ax = plt.subplots(figsize=size)
    ax.bar(labels, values, color=FUND, width=0.5)
    ax.errorbar(
        labels,
        values,
        yerr=[values - interval[0], interval[1] - values],
        fmt="none",
        ecolor=INK,
        capsize=5,
        lw=1.2,
    )
    for i, name in enumerate(names):
        top = max(interval.loc[name, 1], 0)
        p_value = model.pvalues[name]
        label = f"{values[name]:.2f}  " + (
            "(p < 0.01)" if p_value < 0.01 else f"(p = {p_value:.2f})"
        )
        ax.text(i, top + 0.04, label, ha="center", fontsize=9)
    ax.axhline(0, color="#9aa1b1", lw=0.9)
    ax.set_ylim(min(interval[0].min() * 1.25, 0), interval[1].max() * 1.22)
    ax.set_ylabel("Sensitivity (beta)")
    ax.tick_params(axis="x", labelcolor=INK)
    _grid(ax)
    return fig


def value_at_risk(ending_values: np.ndarray, table: pd.DataFrame, capital: float, size=(8.2, 3.3)):
    values = ending_values / 1e6
    grid = np.linspace(values.min(), np.quantile(values, 0.999), 600)
    density = gaussian_kde(values)(grid)
    fig, ax = plt.subplots(figsize=size)
    ax.plot(grid, density, color=FUND)
    ax.fill_between(grid, density, color=FUND, alpha=0.08, lw=0)
    for level, color, height in (("95%", DJIA, 0.62), ("99%", LOSS, 0.34)):
        threshold = table.loc[level, "Ending Value"] / 1e6
        ax.fill_between(grid, density, where=grid <= threshold, color=color, alpha=0.45, lw=0)
        ax.plot([threshold] * 2, [0, density.max() * height], color=color, lw=1.6)
        ax.text(
            threshold - 0.6,
            density.max() * height,
            f"{level} VaR\nloss of USD {table.loc[level, 'VaR'] / 1e6:.1f}M",
            ha="right",
            va="top",
            fontsize=8.5,
        )
    ax.axvline(capital / 1e6, color="#9aa1b1", lw=1, ls="--")
    ax.text(capital / 1e6 + 0.6, density.max() * 1.05, "Starting value USD 50M", fontsize=8.5)
    ax.set_ylim(0, density.max() * 1.15)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Fund value after one year (USD million)")
    ax.tick_params(length=0)
    return fig


def return_distributions(returns: pd.DataFrame, size=(8.2, 4.0)):
    log_returns = np.log1p(returns)
    order = log_returns.std().sort_values().index
    grid = np.linspace(-0.08, 0.08, 500)
    fig, ax = plt.subplots(figsize=size)
    for i, ticker in enumerate(order):
        sample = log_returns[ticker].dropna()
        density = gaussian_kde(sample)(grid)
        scaled = density / 26
        ax.fill_between(grid, i, i + scaled, color=FUND, alpha=0.25, lw=0, zorder=20 - i)
        ax.plot(grid, i + scaled, color=FUND, lw=1.2, zorder=20 - i)
        ax.text(0.0815, i + 0.12, f"{sample.std() * np.sqrt(252):.0%}", fontsize=8.5)
    ax.text(0.0815, len(order) - 0.1, "Annual\nvolatility", fontsize=8, color=MUTED, va="bottom")
    ax.set_yticks(range(len(order)), order)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlim(-0.08, 0.08)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Daily log return")
    _grid(ax, "x")
    return fig


def tracking_difference(versions: pd.DataFrame, benchmark: pd.Series, size=(8.2, 3.2)):
    index = (1 + benchmark).cumprod()
    colors = {"Before futures": DJIA, "Cash equitized": FUND}
    labels = {
        "Before futures": "5% cash, no futures",
        "Cash equitized": "5% cash with 12 long futures",
    }
    fig, ax = plt.subplots(figsize=size)
    for name, color in colors.items():
        gap = ((1 + versions[name]).cumprod() - index) * 100
        ax.plot(gap, color=color, label=labels[name])
        ax.annotate(
            f"{gap.iloc[-1]:+.2f}",
            (gap.index[-1], gap.iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
        )
    ax.axhline(0, color="#9aa1b1", lw=0.9)
    ax.set_ylabel("Gap to DJIA (percentage points)")
    ax.legend(loc="upper left")
    ax.margins(y=0.15)
    _grid(ax)
    _dates(ax)
    return fig


def random_portfolio_histogram(outcomes: pd.Series, fund: float, benchmark: float, size=(4.6, 2.5)):
    fig, ax = plt.subplots(figsize=size)
    counts, _, _ = ax.hist(outcomes, bins=45, color=PALE, edgecolor="white", lw=0.4)
    top = counts.max()
    for value, label, color, side in (
        (benchmark, f"DJIA\n{benchmark:.1%}", DJIA, "right"),
        (fund, f"Fund\n{fund:.1%}", FUND, "left"),
    ):
        ax.plot([value] * 2, [0, top * 1.05], color=color, lw=2)
        shift = 0.006 if side == "left" else -0.006
        ax.text(value + shift, top * 1.18, label, ha=side, va="top", fontsize=8.5)
    ax.set_ylim(0, top * 1.22)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Total return of 5,000 random portfolios")
    ax.tick_params(length=0)
    return fig


def _percent(ax, axis="y", decimals=None):
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.get_major_locator().set_params(steps=[1, 2, 5, 10])
    if decimals is None:
        ticks = target.get_major_locator()()
        decimals = max(0, int(np.ceil(-np.log10(np.diff(ticks).min() * 100) - 1e-9)))
    target.set_major_formatter(PercentFormatter(1, decimals=decimals))


def _place_labels(ax, points: pd.DataFrame, fontsize=8, color=INK, avoid=()):
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    scale = fig.dpi / 72
    pixels = ax.transData.transform(points.to_numpy(dtype=float))
    obstacles = [*pixels, *(ax.transData.transform(point) for point in avoid)]
    placed = []
    spots = [
        (1, 0, "left", "center"),
        (0, 1, "center", "bottom"),
        (0, -1, "center", "top"),
        (-1, 0, "right", "center"),
        (0.75, 0.75, "left", "bottom"),
        (-0.75, 0.75, "right", "bottom"),
        (0.75, -0.75, "left", "top"),
        (-0.75, -0.75, "right", "top"),
    ]
    for index in range(len(pixels)):
        best = None
        for distance in (5.5, 10, 15):
            for dx, dy, ha, va in spots:
                note = ax.annotate(
                    points.index[index],
                    points.iloc[index],
                    xytext=(dx * distance, dy * distance),
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    fontsize=fontsize,
                    color=color,
                )
                box = note.get_window_extent(renderer).expanded(1.04, 1.05)
                overlap = sum(box.overlaps(other) for other in placed) * 10
                overlap += sum(
                    box.x0 - 3 * scale < px < box.x1 + 3 * scale
                    and box.y0 - 3 * scale < py < box.y1 + 3 * scale
                    for k, (px, py) in enumerate(obstacles)
                    if k != index
                )
                score = overlap + distance / 100
                if best is None or score < best[0]:
                    if best is not None:
                        best[1].remove()
                    best = (score, note, box)
                else:
                    note.remove()
        placed.append(best[2])


def sector_prices(prices: pd.DataFrame, sectors: dict, size=(11, 7.2)):
    rebased = prices / prices.bfill().iloc[0] * 100
    fig, axes = plt.subplots(3, 3, figsize=size, sharex=True)
    for ax, sector in zip(axes.flat, SECTOR_ORDER, strict=True):
        names = [ticker for ticker in rebased if sectors[ticker] == sector]
        best = rebased[names].iloc[-1].idxmax()
        for ticker in names:
            leader = ticker == best
            ax.plot(rebased[ticker], color=FUND if leader else PALE, lw=1.8 if leader else 1.1)
        ax.annotate(
            best,
            (rebased.index[-1], rebased[best].iloc[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=8.5,
            va="center",
            annotation_clip=False,
        )
        ax.set_title(sector, fontsize=9.5, loc="left", fontweight="bold")
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        _grid(ax)
    fig.tight_layout(w_pad=2.5)
    return fig


def risk_return(table: pd.DataFrame, holdings: list[str], size=(8.2, 4.6)):
    fig, ax = plt.subplots(figsize=size)
    held = table.index.isin(holdings)
    for mask, color, label in ((~held, PALE, "Not held"), (held, FUND, "Held by the fund")):
        ax.scatter(
            table.loc[mask, "Annual Volatility"],
            table.loc[mask, "Annual Return"],
            s=52,
            color=color,
            edgecolor="white",
            label=label,
            zorder=3,
        )
    ax.axhline(0, color="#9aa1b1", lw=0.9)
    _percent(ax)
    _percent(ax, "x")
    ax.margins(0.06)
    _place_labels(ax, table[["Annual Volatility", "Annual Return"]])
    ax.set_xlabel("Annual volatility")
    ax.set_ylabel("Annual return")
    ax.legend(loc="upper right")
    _grid(ax, "both")
    return fig


def _cells(ax, values, colors, formatter):
    for i, j in zip(*np.where(values.notna()), strict=True):
        red, green, blue, _ = colors(values.iloc[i, j])
        dark = 0.2126 * red**2.2 + 0.7152 * green**2.2 + 0.0722 * blue**2.2 < 0.245
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=(red, green, blue), ec="white", lw=1.8))
        ax.text(
            j,
            i,
            formatter(values.iloc[i, j]),
            ha="center",
            va="center",
            fontsize=8.5,
            color="white" if dark else INK,
        )
    ax.tick_params(length=0, labelcolor=INK, labelsize=8.5)
    ax.spines[:].set_visible(False)


def correlation_matrix(table: pd.DataFrame, pairs: pd.Series, limits, size=(8.2, 4.5)):
    count = len(table)
    lower = table.where(np.tri(count, dtype=bool))
    scale = plt.Normalize(*limits)
    fig, ax = plt.subplots(figsize=size)
    _cells(ax, lower, lambda value: SEQUENTIAL(scale(value)), "{:.2f}".format)
    for i in range(count):
        if pd.isna(table.iloc[i, i]):
            ax.text(i, i, "–", ha="center", va="center", color=MUTED)
        ax.add_patch(Rectangle((i - 0.46, i - 0.46), 0.92, 0.92, fc="none", ec=NAVY, lw=1.1))
    short = {
        "Information": "Info.",
        "Technology": "Tech.",
        "Consumer": "Cons.",
        "Discretionary": "Discr.",
        "Communication": "Comm.",
    }
    names = [[short.get(word, word) for word in name.split()] for name in table.columns]
    ax.set_xticks(range(count), ["\n".join(words) for words in names])
    ax.set_yticks(range(count), table.index)
    ax.set(xlim=(-0.5, count - 0.5), ylim=(count - 0.5, -0.5))

    bar_axis = ax.inset_axes([0.60, 0.915, 0.37, 0.028])
    bar = fig.colorbar(plt.cm.ScalarMappable(scale, SEQUENTIAL), bar_axis, orientation="horizontal")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.ax.set_title("Average correlation", loc="left", fontsize=8.5, color=INK, pad=5)
    ordered = pairs.sort_values(ascending=False)
    lists = (("Most alike", ordered.head(3)), ("Least alike", ordered.tail(3)[::-1]))
    for x, (title, part) in zip((0.60, 0.80), lists, strict=True):
        ax.text(x, 0.76, title, transform=ax.transAxes, fontsize=8.5, fontweight="bold")
        for k, ((first, second), value) in enumerate(part.items()):
            ax.text(
                x,
                0.71 - 0.045 * k,
                f"{first}–{second}  {value:.2f}",
                transform=ax.transAxes,
                fontsize=8.5,
                color=MUTED,
            )
    ax.text(
        0.60,
        0.56,
        "Outlined: stocks within one sector",
        transform=ax.transAxes,
        fontsize=8.5,
        color=MUTED,
    )
    return fig


def signed_percent(value):
    return "0%" if abs(value) < 0.005 else f"{value:+.0%}".replace("-", "−")


def calendar_returns(table: pd.DataFrame, average: pd.Series, limit=0.6, size=(8.2, 4.0)):
    full = [name for name in table.columns if name.isdigit()]
    combined = pd.concat([table, average.to_frame("All 30 stocks").T])
    scale = plt.Normalize(-limit, limit)
    fig, axes = plt.subplots(
        2,
        3,
        figsize=size,
        width_ratios=[1, len(full), 1],
        height_ratios=[len(table), 1],
        gridspec_kw={"wspace": 0.03, "hspace": 0.03},
    )
    first = list(table.columns).index(full[0])
    groups = [table.columns[:first], full, table.columns[first + len(full) :]]
    for row, names in enumerate((table.index, ["All 30 stocks"])):
        for column, years in enumerate(groups):
            ax = axes[row, column]
            part = combined.loc[names, years]
            _cells(ax, part, lambda value: DIVERGING(scale(value)), signed_percent)
            for i, j in zip(*np.where(part.isna()), strict=True):
                ax.text(j, i, "–", ha="center", va="center", color=MUTED)
            if row == 0:
                for j, year in enumerate(years):
                    best = part.index.get_loc(part[year].idxmax())
                    ax.add_patch(
                        Rectangle((j - 0.46, best - 0.45), 0.92, 0.9, fc="none", ec=NAVY, lw=1.6)
                    )
            ax.set_xticks(range(len(years)), years if row == 0 else [])
            ax.xaxis.tick_top()
            ax.set_yticks(range(len(names)), names if column == 0 else [])
            ax.set(xlim=(-0.5, len(years) - 0.5), ylim=(len(names) - 0.5, -0.5))
    for label in axes[1, 0].get_yticklabels():
        label.set_fontweight("bold")
    axes[1, 2].annotate(
        "Outlined: best sector of the period",
        (1, 0),
        xytext=(0, -8),
        xycoords="axes fraction",
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=8.5,
        color=MUTED,
    )
    return fig


def panels(series: list, size=(8.2, 4.4)):
    fig, axes = plt.subplots(len(series), 1, figsize=size, sharex=True)
    for ax, (title, lines, percent) in zip(np.atleast_1d(axes), series, strict=True):
        for name, line, color in lines:
            ax.plot(line, color=color, label=name, lw=1.6)
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold")
        if percent:
            _percent(ax)
        if len(lines) > 1:
            ax.legend(
                loc="lower right", ncols=len(lines), fontsize=8.5, bbox_to_anchor=(1.01, 0.98)
            )
        _grid(ax)
        span = (lines[0][1].index[-1] - lines[0][1].index[0]).days
        if span > 900:
            ax.xaxis.set_major_locator(mdates.YearLocator(2 if span > 3600 else 1))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax.margins(x=0.01)
        else:
            _dates(ax)
    fig.tight_layout()
    return fig


def shrinkage_evidence(
    curve: pd.Series, automatic: float, stability: pd.DataFrame, size=(8.2, 3.5)
):
    fig, (left, right) = plt.subplots(1, 2, figsize=size)
    best = curve.idxmax()
    left.axhline(0, color=DJIA, lw=1)
    left.semilogx(curve.where(curve > -0.6), color=PALE, lw=2.2)
    left.axhline(automatic, color=FUND, lw=2.2)
    left.plot(best, curve.max(), "o", ms=7, color=NAVY, mec="white")
    left.set(xlim=(curve.index[0] * 0.8, 1.15), ylim=(-0.5, curve.max() * 1.3))
    left.annotate(
        f"Best with hindsight ({best:.0%})",
        (best, curve.max()),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        fontsize=8.5,
    )
    left.annotate(
        "Ledoit-Wolf, set by formula",
        (curve.index[0], automatic),
        xytext=(2, -14),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color=FUND,
    )
    left.annotate(
        "No shrinkage",
        (curve.index[0], 0),
        xytext=(2, -13),
        textcoords="offset points",
        fontsize=8.5,
        color=MUTED,
    )
    left.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x * 100:g}%"))
    left.set_xlabel("Fixed shrinkage intensity (log scale)")
    left.set_ylabel("Gain in log-likelihood")
    left.set_title("Better fit on unseen data", loc="left", fontsize=9.5, fontweight="bold")

    for name, color in (("Sample", DJIA), ("Ledoit-Wolf", FUND)):
        line = stability[name]
        right.loglog(line, color=color, lw=2.2)
        right.plot(line, "o", ms=4.5, color=color, mec="white", mew=0.8)
    right.annotate(
        "Sample matrix",
        (stability.index[1], stability["Sample"].iloc[1]),
        xytext=(10, 2),
        textcoords="offset points",
        fontsize=8.5,
        color=MUTED,
    )
    right.annotate(
        "Ledoit-Wolf",
        (stability.index[0], stability["Ledoit-Wolf"].iloc[0]),
        xytext=(8, 6),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color=FUND,
    )
    right.set_xticks(stability.index, [f"{n:,}" for n in stability.index])
    levels = [20, 50, 100, 200, 500, 1_000]
    right.set_yticks(levels, [f"{level:,}" for level in levels])
    right.set_xlabel("Days of data (log scale)")
    right.set_ylabel("Condition number (log scale)")
    right.set_title("Stable with any length of data", loc="left", fontsize=9.5, fontweight="bold")
    for ax in (left, right):
        ax.minorticks_off()
        _grid(ax)
    fig.tight_layout(w_pad=2.5)
    return fig


def expected_return_blend(
    prior: pd.Series, views: pd.Series, posterior: pd.Series, holdings, size=(8.2, 6.4)
):
    order = posterior.sort_values().index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=size)
    view = views.reindex(order)
    low = pd.concat([prior[order], view], axis=1).min(axis=1)
    high = pd.concat([prior[order], view], axis=1).max(axis=1)
    ax.hlines(y, low, high, color="#d5d9e3", lw=2)
    ax.plot(prior[order], y, "o", ms=6.5, color=SKY, label="Market-implied (prior)")
    ax.plot(view, y, "D", ms=5.5, color=DJIA, label="Target price (view)")
    ax.plot(posterior[order], y, "o", ms=8, color=FUND, mec="white", label="Blended (posterior)")
    ax.set_yticks(y, order)
    for label in ax.get_yticklabels():
        label.set_color(INK)
        label.set_fontweight("bold" if label.get_text() in holdings else "normal")
    _percent(ax, "x")
    ax.set_xlabel("Expected 12-month return (holdings in bold)")
    ax.legend(loc="lower right")
    _grid(ax, "x")
    return fig


def paired_bars(
    table: pd.DataFrame, colors, size=(8.2, 3.4), percent=True, decimals=0, fontsize=7.5
):
    fig, ax = plt.subplots(figsize=size)
    x = np.arange(len(table))
    width = 0.8 / table.shape[1]
    for i, (name, color) in enumerate(zip(table.columns, colors, strict=True)):
        position = x - 0.4 + width * (i + 0.5)
        ax.bar(position, table[name], width=width * 0.92, color=color, label=name)
        for left, value in zip(position, table[name], strict=True):
            text = f"{value:.{decimals}%}" if percent else f"{value:.{decimals}f}"
            ax.annotate(
                text,
                (left, value),
                xytext=(0, 3 if value >= 0 else -3),
                textcoords="offset points",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=fontsize,
            )
    ax.axhline(0, color="#9aa1b1", lw=0.9)
    labels = [str(name).replace(" ", "\n", 1) for name in table.index]
    ax.set_xticks(x, labels, fontsize=8)
    ax.tick_params(axis="x", labelcolor=INK)
    if percent:
        _percent(ax)
    ax.margins(y=0.16)
    ax.legend(loc="upper right", ncols=table.shape[1], bbox_to_anchor=(1, 1.12))
    _grid(ax)
    return fig


def sector_comparison(table: pd.DataFrame, size=(6.4, 2.9)):
    data = table.sort_values("Weight")
    y = np.arange(len(data))
    fig, ax = plt.subplots(figsize=size)
    ax.hlines(
        y,
        data[["Weight", "DJIA"]].min(axis=1),
        data[["Weight", "DJIA"]].max(axis=1),
        color="#d5d9e3",
        lw=2.2,
    )
    ax.plot(data["DJIA"], y, "D", ms=6, color=DJIA, label="DJIA")
    ax.plot(data["Weight"], y, "o", ms=7.5, color=FUND, mec="white", label="Active Fund")
    ax.set_yticks(y, data.index)
    ax.tick_params(axis="y", labelcolor=INK)
    for position, gap in zip(y, data["Weight"] - data["DJIA"], strict=True):
        ax.text(0.315, position, f"{gap * 100:+.0f} pts", va="center", fontsize=8.5)
    ax.set_xlim(0, 0.35)
    _percent(ax, "x")
    ax.legend(loc="lower center", ncols=2, fontsize=8.5, bbox_to_anchor=(0.62, 0))
    _grid(ax, "x")
    return fig


def frontier_chart(
    frontier: pd.DataFrame, stocks: pd.DataFrame, points: dict, risk_free: float, size=(8.2, 4.6)
):
    fig, ax = plt.subplots(figsize=size)
    ax.scatter(stocks["Volatility"], stocks["Expected Return"], s=26, color=PALE, zorder=2)
    ax.plot(
        frontier["Volatility"],
        frontier["Expected Return"],
        color=NAVY,
        lw=2,
        label="Efficient frontier within fund limits",
    )
    for name, (volatility, expected, color) in points.items():
        ax.plot(volatility, expected, "o", ms=10, color=color, mec="white", label=name, zorder=5)
    fund = next(iter(points.values()))
    slope = (fund[1] - risk_free) / fund[0]
    line = np.linspace(0, 0.32, 2)
    ax.plot(
        line, risk_free + slope * line, color=FUND, lw=1, ls="--", label="Capital allocation line"
    )
    ax.set_xlim(0.12, ax.get_xlim()[1])
    _percent(ax)
    _percent(ax, "x")
    _place_labels(ax, stocks[["Volatility", "Expected Return"]], 7.5, MUTED)
    ax.set_xlabel("Expected volatility")
    ax.set_ylabel("Expected return")
    ax.legend(loc="upper left", fontsize=8.5)
    _grid(ax, "both")
    return fig


def holdings_tradeoff(sharpe: pd.Series, chosen: int, size=(8.2, 3.0)):
    fig, ax = plt.subplots(figsize=size)
    ax.plot(sharpe, "o-", color=FUND, ms=6)
    ax.plot(chosen, sharpe[chosen], "o", ms=11, color=DJIA, mec="white", zorder=4)
    ax.annotate(
        f"Fund: {chosen} stocks",
        (chosen, sharpe[chosen]),
        xytext=(-4, -16),
        textcoords="offset points",
        fontsize=8.5,
        ha="left",
        va="center",
    )
    for number, value in sharpe.items():
        ax.annotate(
            f"{value:.3f}",
            (number, value),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
        )
    ax.set_ylim(0.40, 0.45)
    ax.set_xticks(sharpe.index)
    ax.set_xlabel("Number of holdings")
    ax.set_ylabel("Expected Sharpe ratio")
    _grid(ax)
    return fig


def monthly_comparison(returns: pd.DataFrame, colors: dict, size=(8.2, 3.2)):
    fig, ax = plt.subplots(figsize=size)
    x = np.arange(len(returns))
    width = 0.8 / returns.shape[1]
    for i, name in enumerate(returns):
        ax.bar(
            x - 0.4 + width * (i + 0.5),
            returns[name],
            width=width * 0.92,
            color=colors[name],
            label=name,
        )
    ax.axhline(0, color="#9aa1b1", lw=0.9)
    ax.set_xticks(x, [f"{date:%b %y}" for date in returns.index], fontsize=8)
    ax.tick_params(axis="x", labelcolor=INK)
    _percent(ax)
    ax.margins(y=0.14)
    ax.legend(loc="upper right", ncols=returns.shape[1], bbox_to_anchor=(1, 1.13))
    _grid(ax)
    return fig


def weight_drift(weights: pd.DataFrame, targets: pd.Series, band: float, size=(8.2, 3.2)):
    drift = weights[targets.index] - targets
    movers = drift.iloc[-1].sort_values()
    highlight = {movers.index[-1]: FUND, movers.index[-2]: SKY, movers.index[0]: DJIA}
    fig, ax = plt.subplots(figsize=size)
    ax.axhspan(-band, band, color="#eef2ff", zorder=0)
    for ticker in drift:
        color = highlight.get(ticker, "#c9cedb")
        ax.plot(
            drift[ticker],
            color=color,
            lw=2 if ticker in highlight else 1,
            zorder=3 if ticker in highlight else 2,
        )
        if ticker in highlight:
            ax.annotate(
                f"{ticker} {drift[ticker].iloc[-1] * 100:+.1f}",
                (drift.index[-1], drift[ticker].iloc[-1]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
            )
    ax.text(
        drift.index[2],
        band - 0.003,
        "Rebalancing band: 5 points either side",
        va="top",
        fontsize=8.5,
        color=MUTED,
    )
    ax.set_ylim(-band * 1.15, band * 1.15)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:+.0f}" if v else "0"))
    ax.set_ylabel("Drift from target (points)")
    _grid(ax)
    _dates(ax)
    return fig


def waterfall(parts: pd.Series, total_label="Total", size=(8.2, 3.4)):
    fig, ax = plt.subplots(figsize=size)
    start = 0.0
    for i, (_, value) in enumerate(parts.items()):
        ax.bar(i, value, bottom=start, color=FUND if value >= 0 else LOSS, width=0.68)
        top = max(start, start + value)
        ax.text(i, top + 0.003, f"{value * 100:+.1f}", ha="center", fontsize=8)
        start += value
    ax.bar(len(parts), start, color=NAVY, width=0.68)
    ax.text(
        len(parts),
        start + 0.003,
        f"{start * 100:.1f}",
        ha="center",
        fontsize=8.5,
        fontweight="bold",
    )
    ax.set_xticks(range(len(parts) + 1), [*parts.index, total_label], fontsize=8)
    ax.tick_params(axis="x", labelcolor=INK)
    ax.set_ylim(min(0, ax.get_ylim()[0]), parts.cumsum().max() * 1.12)
    _percent(ax)
    _grid(ax)
    return fig


def attribution_bars(table: pd.DataFrame, size=(8.2, 3.8)):
    data = table.drop(index="Total", errors="ignore").sort_values("Total")
    y = np.arange(len(data))
    fig, ax = plt.subplots(figsize=size)
    ax.barh(y + 0.19, data["Allocation"], height=0.36, color=SKY, label="Sector allocation")
    ax.barh(y - 0.19, data["Selection"], height=0.36, color=FUND, label="Stock selection")
    ax.axvline(0, color="#9aa1b1", lw=0.9)
    ax.set_yticks(y, data.index)
    ax.tick_params(axis="y", labelcolor=INK)
    edge = max(data[["Allocation", "Selection"]].max().max(), 0) * 1.18
    for position, value in zip(y, data["Total"], strict=True):
        ax.text(
            edge,
            position,
            f"{value * 100:+.1f}",
            va="center",
            ha="right",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_xlim(right=edge * 1.02)
    _percent(ax, "x")
    ax.set_xlabel("Contribution to return above the DJIA (total in bold, points)")
    ax.legend(loc="lower right", bbox_to_anchor=(0.93, 0.02))
    _grid(ax, "x")
    return fig


def scenario_panels(paths: dict, size=(10.5, 3.3)):
    fig, axes = plt.subplots(1, len(paths), figsize=size)
    for ax, (name, frame) in zip(axes, paths.items(), strict=True):
        growth = 100 * (1 + frame).cumprod()
        ax.plot(growth.iloc[:, 0], color=FUND, lw=1.7, label="Active Fund weights")
        ax.plot(growth.iloc[:, 1], color=DJIA, lw=1.4, label="DJIA (DIA)")
        ax.axhline(100, color="#9aa1b1", lw=0.8)
        ax.set_title(name, loc="left", fontsize=9.5, fontweight="bold")
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        _grid(ax)
    axes[0].set_ylabel("Value of 100 invested")
    axes[0].legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    return fig


def simulation_fan(paths: np.ndarray, size=(8.2, 3.4)):
    values = paths / 1e6
    days = np.arange(values.shape[1])
    levels = np.percentile(values, [1, 5, 25, 50, 75, 95, 99], axis=0)
    fig, ax = plt.subplots(figsize=size)
    for low, high, alpha in ((0, 6, 0.10), (1, 5, 0.18), (2, 4, 0.30)):
        ax.fill_between(days, levels[low], levels[high], color=FUND, alpha=alpha, lw=0)
    ax.plot(days, levels[3], color=NAVY, lw=2)
    for index, label in ((6, "99%"), (5, "95%"), (3, "Median"), (1, "5%"), (0, "1%")):
        ax.annotate(
            f"{label}: {levels[index, -1]:.0f}M",
            (days[-1], levels[index, -1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
        )
    ax.axhline(values[0, 0], color="#9aa1b1", lw=0.8, ls="--")
    ax.set_xlabel("Trading days")
    ax.set_ylabel("Fund value (USD million)")
    ax.margins(x=0)
    _grid(ax)
    return fig


def market_events(level: pd.Series, events: list, size=(8.2, 3.0)):
    fig, ax = plt.subplots(figsize=size)
    line = 100 * level / level.iloc[0]
    ax.plot(line, color=FUND, lw=1.9)
    ax.fill_between(line.index, line, line.min() * 0.96, color=FUND, alpha=0.07, lw=0)
    span = line.max() - line.min()
    for number, (date, _, shift, offset) in enumerate(events, start=1):
        value = line.asof(pd.Timestamp(date))
        height = value + offset * span
        position = pd.Timestamp(date) + pd.Timedelta(days=shift)
        ax.plot([pd.Timestamp(date), position], [value, height], color="#9aa1b1", lw=0.9)
        ax.plot(pd.Timestamp(date), value, "o", ms=5, color=FUND, mec="white")
        ax.text(
            position,
            height,
            str(number),
            ha="center",
            va="center",
            color="white",
            fontsize=8,
            fontweight="bold",
            bbox={"boxstyle": "circle,pad=0.28", "fc": NAVY, "ec": "none"},
        )
    ax.set_ylim(line.min() * 0.96, line.max() * 1.06)
    ax.set_ylabel("Value of 100 invested")
    _grid(ax)
    _dates(ax)
    return fig


def payoff(table: pd.DataFrame, size=(8.2, 3.2)):
    colors = {"No futures": DJIA, "Cash equitized": FUND, "Short hedge": MARKET}
    fig, axes = plt.subplots(1, 2, figsize=size, width_ratios=[1.15, 1])
    for name in table:
        axes[0].plot(
            table[name], color=colors[name], label=name, lw=2 if name != "No futures" else 1.5
        )
    axes[0].set_title("Fund return over one year", loc="left", fontsize=9.5, fontweight="bold")
    axes[0].legend(loc="upper left", fontsize=8.5)
    for name in ("No futures", "Cash equitized"):
        axes[1].plot(table[name] - table.index, color=colors[name], label=name, lw=2)
    axes[1].set_title("Gap to the DJIA", loc="left", fontsize=9.5, fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=8.5)
    for ax, decimals in zip(axes, (0, 1), strict=True):
        ax.axhline(0, color="#9aa1b1", lw=0.9)
        _percent(ax, "y", decimals)
        _percent(ax, "x")
        ax.set_xlabel("DJIA return over one year")
        _grid(ax)
    fig.tight_layout(w_pad=2)
    return fig


def run_checks(folder: Path = DATA_FOLDER) -> pd.DataFrame:
    config = FundConfig()
    data = load_market_data(folder / "market_data.xlsx")
    targets = load_target_prices(folder / "target_prices_djia.xlsx")["Target price"]
    factors = load_factors(folder / "F-F_Research_Data_Factors_daily.xlsx")
    risk_free = daily_risk_free(data)
    model = build_expected_returns(data, targets, config)
    weights = select_portfolio(model, config)
    active = backtest_active(weights, data, config)
    dates = active.returns.index
    benchmark = djia_total_return(data, config).loc[dates]
    passive = simulate_passive_fund(data, benchmark, risk_free, config)
    checks = []

    def record(name, passed, detail):
        checks.append({"Check": name, "Result": "Pass" if passed else "FAIL", "Detail": detail})

    divisor = implied_divisor(data, config)
    periods = [divisor[:"2024-11-07"], divisor["2024-11-08":"2025-10-29"], divisor["2025-10-30":]]
    spread = max(part.std() / part.mean() for part in periods)
    record(
        "Index rebuilt from 30 member prices",
        spread < 1e-6,
        f"Divisor constant within each period (max variation {spread:.0e})",
    )
    dia = data.total_returns.loc[dates, "DIA"]
    gap = performance_summary(benchmark, risk_free)["CAGR"]
    gap -= performance_summary(dia, risk_free)["CAGR"]
    record(
        "DJIA total return against the DIA ETF",
        0 < gap < 0.004,
        f"Index ahead by {gap:.2%} a year, in line with the ETF's 0.16% fee",
    )
    stocks = data.total_returns.loc["2018-10-02":"2024-09-30", list(weights.index)].mean(axis=1)
    link = pd.concat([stocks, factors["Mkt-RF"]], axis=1, join="inner").corr().iloc[0, 1]
    record(
        "Factor file matches the market",
        link > 0.9,
        f"Correlation with the fund's stocks {link:.2f}",
    )

    altered = load_market_data(folder / "market_data.xlsx")
    rng = np.random.default_rng(1)
    for frame in (altered.close, altered.adjusted, altered.traded, altered.dividends):
        future = frame.index > pd.Timestamp(config.decision_date)
        frame.loc[future] *= rng.uniform(0.5, 2.0, (future.sum(), frame.shape[1]))
    blind = select_portfolio(build_expected_returns(altered, targets, config), config)
    change = (blind.reindex(weights.index).fillna(0) - weights).abs().max()
    record(
        "No look-ahead in stock selection",
        change < 1e-12,
        f"Weights unchanged when all later data is scrambled (max change {change:.0e})",
    )

    names, prior = list(model.prior.index), model.prior.values
    picks = np.eye(len(names))[[names.index(t) for t in model.views.index]]
    scaled = config.tau * model.covariance.values
    confidence = config.view_confidence
    omega = np.diag(np.diag(picks @ scaled @ picks.T)) * (1 - confidence) / confidence
    precision = np.linalg.inv(scaled) + picks.T @ np.linalg.inv(omega) @ picks
    direct = np.linalg.solve(
        precision,
        np.linalg.inv(scaled) @ prior + picks.T @ np.linalg.inv(omega) @ model.views.values,
    )
    error = np.abs(direct - model.posterior.values).max()
    record(
        "Black-Litterman returns, second formula", error < 1e-10, f"Largest difference {error:.0e}"
    )

    chosen = list(weights.index)
    excess = model.posterior[chosen].values - model.risk_free
    sigma = model.posterior_covariance.loc[chosen, chosen].values
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    for sector, (low, high) in config.sector_bands.items():
        mask = np.array([SECTORS[t] == sector for t in chosen], dtype=float)
        constraints.append({"type": "ineq", "fun": lambda w, m=mask, b=low: m @ w - b})
        constraints.append({"type": "ineq", "fun": lambda w, m=mask, b=high: b - m @ w})
    best = max(
        -minimize(
            lambda w: -(excess @ w) / np.sqrt(w @ sigma @ w),
            rng.dirichlet(np.ones(len(chosen))),
            bounds=[(0, config.max_weight)] * len(chosen),
            constraints=constraints,
            method="SLSQP",
            options={"ftol": 1e-12, "maxiter": 500},
        ).fun
        for _ in range(10)
    )
    ours = ex_ante_statistics(weights, model)["Sharpe Ratio"]
    record(
        "Optimizer, direct search", abs(best - ours) < 1e-6, f"Sharpe {ours:.5f} against {best:.5f}"
    )
    bands = constraint_report(weights, config)["Within band"].all()
    limits = weights.max() <= config.max_weight + 1e-6 and abs(weights.sum() - 1) < 1e-9
    record(
        "Mandate limits",
        bool(bands and limits),
        f"{len(weights)} stocks, largest {weights.max():.1%}, all sectors within bands",
    )

    prices = data.adjusted
    start, end, swap = config.inception_date, config.end_date, config.index_change_date
    invested = config.initial_capital / (1 + config.cost_rate)
    total = 0.0
    for ticker, weight in weights.items():
        if ticker in config.index_replacements:
            new = config.index_replacements[ticker]
            total += (
                invested
                * weight
                * prices.loc[swap, ticker]
                / prices.loc[start, ticker]
                * prices.loc[end, new]
                / prices.loc[swap, new]
            )
        else:
            total += invested * weight * prices.loc[end, ticker] / prices.loc[start, ticker]
    difference = active.nav.iloc[-1] - total
    record(
        "Active fund value, buy-and-hold formula",
        abs(difference) < 5_000,
        f"Difference USD {difference:,.0f} (cost of the index-change trade)",
    )
    residual = active.profit.sum() - active.costs - (active.nav.iloc[-1] - config.initial_capital)
    record("Contributions add up to the return", abs(residual) < 1, f"Residual USD {residual:.4f}")

    wealth, peak, worst = 1.0, 1.0, 0.0
    for value in active.returns:
        wealth *= 1 + value
        peak = max(peak, wealth)
        worst = min(worst, wealth / peak - 1)
    summary = performance_summary(active.returns, risk_free)
    same = (
        abs(wealth - 1 - summary["Total Return"]) < 1e-12
        and abs(worst - summary["Max Drawdown"]) < 1e-12
    )
    record("Return and drawdown, step-by-step loop", same, f"{wealth - 1:.2%} and {worst:.2%}")
    brinson = brinson_attribution(active.weights, passive.weights, data.total_returns.loc[dates])
    held = data.total_returns.loc[dates]
    gross = (1 + (active.weights * held[active.weights.columns]).sum(axis=1)).prod()
    gross -= (1 + (passive.weights * held[passive.weights.columns]).sum(axis=1)).prod()
    record(
        "Attribution adds up to the active return",
        abs(brinson["Total"].sum() - gross) < 1e-9,
        f"{brinson['Total'].sum():.2%} before costs",
    )

    history = data.total_returns.loc[config.estimation_start : config.decision_date]
    ending = simulate_fund_paths(weights, history, model.prior, config)[:, -1]
    drift = weights @ model.prior[weights.index]
    volatility = np.sqrt(weights @ model.covariance.loc[chosen, chosen] @ weights)
    draws = np.exp(drift - volatility**2 / 2 + volatility * rng.standard_normal(1_000_000))
    simulated = 1 - np.quantile(ending, 0.05) / config.initial_capital
    normal = 1 - np.quantile(draws, 0.05)
    record(
        "95% VaR against a lognormal model",
        abs(simulated - normal) < 0.03,
        f"{simulated:.1%} simulated, {normal:.1%} lognormal",
    )

    tracking = (passive.returns["Cash equitized"] - benchmark).std() * np.sqrt(252)
    record("Passive fund tracks the index", tracking < 0.05, f"Tracking error {tracking:.2%}")
    level = data.close.loc[start, "^DJI"]
    contracts = 2_500_000 / (level * 5)
    record(
        "Futures contracts, by hand",
        round(contracts) == passive.contracts.iloc[0],
        f"2,500,000 / ({level:,.2f} x 5) = {contracts:.2f}",
    )
    return pd.DataFrame(checks)


if __name__ == "__main__":
    results = run_checks()
    print(results.to_string(index=False))
    if (results["Result"] != "Pass").any():
        raise SystemExit("One or more checks failed.")
    print(f"\nAll {len(results)} checks passed.")
