# Portfolio Construction for DJIA Funds: From Black-Litterman to Index Replication

This project aims to build and evaluate two model funds of USD 50 million each, benchmarked to the Dow Jones Industrial Average (DJIA). The work involves stock selection with the Black-Litterman model, backtesting, performance attribution, risk simulation, and index replication with futures.

## 1. Supervisor

Ms. Nguyen Thi Hoang Anh, PhD - Foreign Trade University, HCMC Campus

## 2. Timeline

Project start to end: December 2025

## 3. Scope of work

Construct two funds from the 30 DJIA stocks:

* **Active Fund** – 12 stocks across nine sectors, long only, at most 10% in each stock at purchase
* **Passive Fund** – all 30 stocks, with index futures covering the 5% held in cash

The 12 stocks in the Active Fund:

* IBM, Salesforce (CRM), Microsoft (MSFT) – Information Technology
* Goldman Sachs (GS), Travelers (TRV) – Financials
* Johnson & Johnson (JNJ) – Health Care
* Walmart (WMT) – Consumer Staples
* Amazon (AMZN) – Consumer Discretionary
* Boeing (BA) – Industrials
* Verizon (VZ) – Communication Services
* Chevron (CVX) – Energy
* Dow Inc. (DOW) – Materials, replaced by Sherwin-Williams (SHW) when the DJIA changed in November 2024

Perform the analysis in two separate periods:

* Estimation: 2018-10-01 to 2024-09-30
* Backtest: 2024-10-01 to 2025-11-20

Evaluate both funds against the DJIA, and the Active Fund also against the S&P 500.

## 4. Methodology

### 4.1. Data Collection

* Prices, dividends, splits and shares outstanding retrieved from Yahoo Finance.
* Daily Fama-French factors taken from the Kenneth R. French Data Library.
* 12-month target prices set by the team and compared with published broker targets.

### 4.2. Expected Risk and Return

* Covariance matrix estimated with Ledoit-Wolf shrinkage, which reduces noise from past data.
* Expected returns estimated with the Black-Litterman model, which combines:
  * Returns implied by the market
  * The team's target prices, at 50% confidence

### 4.3. Portfolio Construction

* The Active Fund is the portfolio with the highest expected Sharpe Ratio within the stock and sector limits.
* It is rebalanced only when a weight moves more than 5 points from its target.
* The Passive Fund holds the same number of shares of every DJIA stock, as the index does.
* Trading costs of 0.20% are applied to both funds.

### 4.4. Performance and Risk Evaluation

* Performance is explained using:
  * Brinson attribution (sector weights and stock selection)
  * Fama-French three-factor model
* Risk is measured using:
  * Monte Carlo simulation (10,000 one-year paths) for Value at Risk and Expected Shortfall
  * Replays of past market periods
* Results are tested with different inputs, 5,000 random portfolios and 14 validation checks.

## 5. Key Results & Insights

### 5.1. Active Fund Performance (Backtest Period)

* The fund returned 21.10%, against 10.60% for the DJIA and 16.15% for the S&P 500.
* Volatility was the same as the DJIA's (16.5% against 16.4%) → the higher return did not come with larger price swings.
* The Sharpe Ratio reached 0.85, against 0.36 for the DJIA.
* The largest fall was slightly deeper than the DJIA's (17.6% against 15.9%), but the fund recovered 24 days sooner.

### 5.2. Sources of Return

* Stock selection added 8.0 of the 10.8 points gained over the DJIA before costs, and sector weights added 2.8 → choosing the right companies mattered most.
* Goldman Sachs, IBM, Walmart and Johnson & Johnson earned 76% of net profit → profit was concentrated in a few stocks but spread across four sectors.
* The fund did not hold UnitedHealth, which was 9% of the DJIA at the start and lost 45%.
* Salesforce was the weakest holding and cost the fund 1.5 points.

### 5.3. Passive Fund Insights

* The fund returned 10.34%, only 0.26 points below the DJIA.
* Index futures cut tracking error from 0.88% to 0.18% → idle cash is the main reason an index fund drifts from its benchmark.
* A full futures hedge returned 4.88%, close to Treasury bills → hedging protects capital but is not a source of return.

### 5.4. Robustness

* The Active Fund beat the DJIA in all eight cases tested, with returns from 16.0% to 23.3%.
* Without the team's target prices, the return falls to 16.0% → these views added about 5 points.
* The fund beat 89% of random portfolios built under the same limits.
* The lead over the DJIA is not yet statistically significant (t-statistic 1.5) → a longer record is needed.

## 6. Disclaimer

This project is intended for educational purposes only. Both funds are simulated, and no real money was invested.
