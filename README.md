# MSFT Value at Risk & Stress Testing

A Python and SQLite pipeline that estimates the one-day market risk of a position in Microsoft (MSFT) stock. Value at Risk (VaR) is calculated with a parametric (normal) model and with historical simulation, and the two are compared to show where the normal assumption breaks down.

## Results

1-day VaR on a hypothetical $100,000 MSFT position:

| Confidence | Parametric (normal) | Historical |
|---|---|---|
| 95% | 2.76% ($2,762.24) | 2.66% ($2,658.67) |
| 99% | 3.95% ($3,947.81) | 4.25% ($4,247.61) |

At 95% confidence the two methods are closely aligned. At 99%, the parametric estimate is about 7% lower than the historical estimate, meaning the normal model understates the size of extreme daily losses.

This is consistent with the distribution of returns. MSFT's daily returns have an excess kurtosis of 8.90, compared with 0 for a normal distribution, so large moves occur far more often than a normal model assumes. Skewness is mildly positive (0.33), meaning the largest up days have been somewhat larger than the largest down days over this period. The underestimation of losses at 99% is therefore driven by the heavy tails rather than by a negative skew.

| Statistic | Value |
|---|---|
| Mean daily return | 0.099% |
| Daily volatility | 1.74% |
| Annualized volatility | 27.62% |
| Excess kurtosis | 8.90 |
| Skewness | 0.33 |

![Distribution of daily returns with VaR thresholds](outputs/return_distribution.png)

*Log-scale histogram of daily returns. The normal curve falls away by about ±6%, yet MSFT had several days beyond ±9%. These heavy tails are why parametric VaR understates 99% risk.*

Interpretation: on roughly 95% of trading days, the loss on a $100,000 position is not expected to exceed about $2,700. On approximately 1 day in 20, the loss will be larger.

## Pipeline

```
download_data.py  →  msft_daily.csv  →  ingest.py  →  risk.db  →  analyze_risk.py
```

`download_data.py` retrieves daily MSFT prices from Yahoo Finance and saves a fixed snapshot, so results remain reproducible. The published results use data through November 25, 2026; changing the end date (or the ticker) and re-running the pipeline produces the same analysis on current data.

`ingest.py` cleans the data and loads it into SQLite through a staging table. The target table enforces a primary key on date, NOT NULL on every column, and CHECK constraints that reject non-positive prices and internally inconsistent rows (for example, a high below the close). The script reports the number of rejected rows and lists them for review.

`analyze_risk.py` reads the validated prices and computes returns, volatility, VaR, distribution statistics, the rolling VaR backtest and historical stress tests.

## Data

| | |
|---|---|
| Source | Yahoo Finance (yfinance) |
| Period | January 2, 2015 – November 25, 2026 |
| Observations | 2,993 trading days |
| Adjustment | Split- and dividend-adjusted |
| Retrieved | November 26, 2026 |

### Validation note

The initial load rejected one row (May 30, 2017). On review, the row was valid: MSFT closed at its daily high, but dividend adjustment produced a floating-point difference of 1e-14, leaving the adjusted close marginally above the adjusted high and failing the `high >= close` constraint.

Excluding a valid trading day would have combined two days of returns into one, so a tolerance of 0.000001 was added to the price-consistency checks. Invalid prices are still rejected, and all rows now load.

## Methodology

Daily simple returns are calculated from adjusted closing prices. Volatility is the sample standard deviation of returns, annualized using √252 trading days.

Parametric VaR assumes normally distributed returns:

```
VaR = −(μ + z · σ)
```

where μ is the mean daily return, σ is daily volatility, and z is the left-tail normal quantile (−1.645 at 95%, −2.326 at 99%).

Historical VaR is the negative of the 5th or 1st percentile of observed daily returns and makes no distributional assumption.

Returns are negative for losses; VaR is reported as a positive loss.

## Backtesting

To test whether each model would have held up in practice, VaR is re-estimated every day from the previous 250 trading days of returns only. Each estimate is shifted forward one day, so no forecast uses information from the day it is tested against. The backtest covers 2,742 trading days, from December 31, 2015 to November 25, 2026.

A day is counted as an exception when the actual return is below −VaR. At 95% confidence, exceptions are expected on about 5% of days (≈137); at 99%, on about 1% (≈27). The Kupiec proportion-of-failures test checks whether each observed exception rate is statistically consistent with its target (χ² with 1 degree of freedom; critical value 3.84 at the 5% level).

| Method | Confidence | Expected | Actual | Rate | LR Statistic | p-value | Result |
|---|---|---|---|---|---|---|---|
| Parametric | 95% | 137.10 | 149 | 5.43% | 1.06 | 0.3035 | Pass |
| Parametric | 99% | 27.42 | 58 | 2.12% | 26.09 | <0.0001 | Fail |
| Historical | 95% | 137.10 | 157 | 5.73% | 2.91 | 0.0880 | Pass |
| Historical | 99% | 27.42 | 45 | 1.64% | 9.54 | 0.0020 | Fail |

Both models are reliable at 95% confidence. At 99%, both fail: parametric VaR was breached on 2.1% of days instead of 1%, and historical VaR on 1.6%. The normal model's failure is the more severe, consistent with the fat tails in MSFT's returns. Historical simulation also falls short because a 250-day window contains only two or three observations in the worst 1% of days, which makes its estimate of the extreme tail unstable.

### Early observation: March 2020

The rolling estimates show how slowly a 250-day window reacts to a sudden shock. Parametric 99% VaR was 3.08% on March 3, 2020 and had only risen to 4.38% by March 16, when MSFT fell 14.74%. VaR then peaked at 5.44% on March 31, after the worst losses had passed.

| Date | Daily return | Parametric 99% VaR | Exception |
|---|---|---|---|
| 2020-03-03 | −4.79% | 3.08% | Yes |
| 2020-03-09 | −6.78% | 3.27% | Yes |
| 2020-03-12 | −9.48% | 3.64% | Yes |
| 2020-03-16 | −14.74% | 4.38% | Yes |
| 2020-03-31 | −1.57% | 5.44% | No |

Because every day in the window carries equal weight, the estimate was lowest just before the crash and highest just after it. This lag is a known weakness of equally weighted rolling VaR and motivates an EWMA volatility model, which places more weight on recent returns.

![Daily returns against rolling 99% VaR, with exceptions marked](outputs/var_backtest.png)

*Daily returns against rolling 99% VaR. Exceptions cluster in early 2020 and in 2021–2022 rather than spreading evenly. Historical VaR also shows a "ghost effect": it stays elevated for exactly one year after March 2020, then jumps back when the crash days leave the 250-day window, although nothing changed in the market that day.*

## Stress Testing

The backtest measures how often VaR is breached. Stress testing measures how large the losses actually were, using historical prices directly rather than a model.

### Worst single days

| Date | Return | Parametric 99% VaR | Loss ÷ VaR | Loss on $100,000 |
|---|---|---|---|---|
| 2020-03-16 | −14.74% | 4.38% | 3.36x | $14,739 |
| 2026-01-29 | −9.99% | 3.50% | 2.86x | $9,993 |
| 2020-03-12 | −9.48% | 3.64% | 2.61x | $9,484 |
| 2022-10-26 | −7.72% | 4.79% | 1.61x | $7,716 |
| 2016-04-22 | −7.17% | 3.75% | 1.91x | $7,171 |
| 2020-02-27 | −7.05% | 2.75% | 2.56x | $7,046 |
| 2020-03-09 | −6.78% | 3.27% | 2.07x | $6,777 |
| 2020-09-03 | −6.19% | 5.80% | 1.07x | $6,195 |
| 2025-01-30 | −6.18% | 3.00% | 2.06x | $6,181 |
| 2024-10-31 | −6.05% | 2.64% | 2.29x | $6,053 |

All ten of the worst days breached the 99% VaR, most by a factor of two to three. VaR marks where the tail begins, not how deep it goes, which is the gap Expected Shortfall is designed to fill. Five of the ten (April 22, 2016; October 26, 2022; October 31, 2024; January 30, 2025; and January 29, 2026) were the trading day after Microsoft reported quarterly earnings. Half of the worst losses were therefore company-specific events rather than market-wide crashes, a form of event risk that a model built on past volatility cannot anticipate and that diversification would reduce.

### Maximum drawdown

The largest peak-to-trough decline was **−37.15%**, from November 19, 2021 to November 3, 2022 (240 trading days). The price recovered to its previous peak on June 15, 2023, 393 trading days after the peak. On a $100,000 position, the loss at the trough was $37,149.

![Drawdown from previous peak over time](outputs/drawdown.png)

*The COVID crash was deep but brief, recovering within months. The 2022 decline was deeper and lasted almost a year.*

### Crisis periods

| Period | Dates | Total return | Loss on $100,000 | Worst day | Max drawdown | 99% VaR exceptions |
|---|---|---|---|---|---|---|
| China selloff | Aug 10 – Aug 25, 2015 | −13.93% | −$13,930 | −5.67% (Aug 21) | −14.39% | N/A* |
| Q4 2018 selloff | Oct 1 – Dec 24, 2018 | −18.23% | −$18,228 | −5.43% (Oct 10) | −18.23% | 4 |
| COVID crash | Feb 19 – Mar 23, 2020 | −27.39% | −$27,392 | −14.74% (Mar 16) | −27.69% | 8 |
| 2022 rate hikes | Nov 19, 2021 – Nov 3, 2022 | −37.15% | −$37,149 | −7.72% (Oct 26) | −37.15% | 17 |

*\*Before the backtest period begins.*

The sharpest crash and the largest loss came from different events. The COVID crash produced the worst single days and broke 99% VaR on 8 of roughly two dozen trading days, while the 2022 decline lost more in total but built up gradually over almost a year, with most days staying within VaR. Daily VaR can therefore appear adequate while losses accumulate, which is why drawdown needs to be monitored alongside it.

## Possible Extensions

- Expected Shortfall, to measure the average loss beyond VaR
- EWMA volatility, to make VaR react faster to changing market conditions
- Christoffersen independence test, to test formally whether exceptions cluster
- Extending the analysis to a multi-asset portfolio

## Limitations

- Results apply to a single stock, not a diversified portfolio.
- Parametric VaR assumes normal returns, which the kurtosis result shows does not hold in the tails.
- Historical VaR assumes the past ~12 years are representative of future risk.
- Both methods assume constant volatility, although volatility clusters in practice.
- The Kupiec test checks how many exceptions occur, not when. Exceptions clustered in periods such as March 2020, which a test of independence (such as Christoffersen's) would assess.
- The sample begins in 2015 and does not include the 2008 financial crisis.

## Usage

```bash
pip install -r requirements.txt
python download_data.py   # only required to refresh the data
python ingest.py
python analyze_risk.py
```

**Tools:** Python (pandas, NumPy, SciPy, Matplotlib), SQLite, yfinance
