# SignalLab research report: ML ranking signals for sector ETFs, net of costs

**Author:** Ikram Gafai · **Date:** 21 Dec 2026 · **Status:** complete prototype study; all portfolio results are **simulated backtests**, not live trading.

Every number below is generated from the committed files in [`results/`](../results). Tables: [`results/summary/results_tables.md`](../results/summary/results_tables.md). Protocol: [`docs/RESEARCH_PROTOCOL.md`](../docs/RESEARCH_PROTOCOL.md).

---

## 1. Executive summary

**Question.** Do machine-learning models using historical price, momentum and volatility information provide useful out-of-sample *ranking* signals beyond simple quantitative baselines, after realistic trading costs?

**Setup.**
- Nine Select Sector SPDR ETFs, ranked each month-end. The top three are bought at the next open; 5 bps is charged per unit traded.
- Ridge regression and XGBoost are trained on 16 point-in-time features. They are retrained annually with purged, embargoed, expanding windows.
- Hyperparameters were selected on 2010–2018 only and frozen in a commit before the 2019–2026 test period was run (95 monthly decisions).

**Answer: no. Machine learning did not improve over the simple baseline.** Under the pre-registered decision rule, the outcome for both models is **"no improvement"**.

| Test period 2019–2026, net of 5 bps | XGBoost (primary) | Ridge | 12-1 momentum (baseline) | Equal weight |
|---|---:|---:|---:|---:|
| Mean monthly Spearman IC [95% CI] | +0.002 [−0.074, +0.072] | +0.045 [−0.044, +0.135] | −0.001 [−0.060, +0.058] | n/a |
| Annualised net return | 12.91% | 15.69% | 17.82% | 15.11% |
| Max drawdown | −42.3% | −42.6% | −28.4% | −34.5% |
| One-way turnover per year | 7.2× | 6.6× | 2.5× | 0.2× |
| Model − momentum: ΔIC [95% CI] | +0.003 [−0.100, +0.102] | +0.046 [−0.068, +0.158] | | |
| Model − momentum: Δ monthly net return [95% CI] | −0.30% [−0.92, +0.32] | −0.07% [−0.63, +0.48] | | |

**Secondary findings.**
- The baseline itself had no measurable skill in this period: momentum's test IC was −0.001.
- No strategy's monthly net excess return over equal weight has a 95 % interval that excludes zero.
- XGBoost's predictions had a higher RMSE than a zero forecast (0.0421 vs 0.0411).
- Its 7.2× one-way turnover cost 0.81 %/yr at 5 bps and about 4 %/yr at 25 bps.

**Key limitation.** The test has low power. With nine assets and 95 months, a monthly IC has an SD of about 0.4. The smallest IC *difference* this design could reliably detect is about 0.14, a large effect for cross-sectional equity signals. The result therefore rules out large ML advantages in this setting; it cannot rule out small ones.

---

## 2. Why this question

The claim that tree ensembles on price features beat simple factor rules is common, and so are backtests that support it through leakage, test-period tuning or ignored costs. This study is designed to show what a pre-registered, leakage-tested, cost-aware evaluation concludes on a small, liquid universe.

A negative result was an acceptable outcome in advance (protocol section 1).

## 3. Data

- **Source.** Yahoo Finance daily bars via `yfinance` 1.9.0 (collected 2026-12-21). The panel has 7,041 common sessions, 1998-12-22 to 2026-12-18, for 9 sector ETFs and SPY.
- **Storage.** Raw data is write-once with SHA-256 provenance. Price files are not committed, because Yahoo's terms forbid redistribution; their hashes are committed.
- **Total return.** Computed explicitly from split-adjusted prices and ex-date dividends; see [`docs/DATA.md`](../docs/DATA.md). It matches Yahoo's Adj Close to a median of 1.5e-7 per day. The residual difference is the known multiplicative-vs-additive dividend convention.
- **Quality findings:**
  - one stale zero-volume bar (XLI, 1999);
  - the 2016 XLRE carve-out, recorded by Yahoo as a 1.231 "split" of XLF;
  - 2-for-1 splits on five funds in Dec 2025;
  - three calendar gaps, all of them known closures.

  Nothing was repaired.

## 4. Methods

- **Universe and timing.**
  - Signal: the last session of each month, using information up to that close.
  - Execution: the next session's open. Same-bar fills are impossible by construction and guarded by tests.
  - Holding: until the next rebalance execution.
  - Label: the 21-session forward open-to-open total return, demeaned across the nine ETFs.
- **Features (16).**
  - lagged returns (1, 5, 21 sessions);
  - momentum (63, 126, 12-1);
  - volatility (21, 63, ratio);
  - volume change;
  - distance from the 50- and 200-session averages;
  - 252-session drawdown;
  - 63-session return relative to SPY;
  - SPY's 21-session volatility and return.

  Each feature has a declared lookback (protocol section 6). Asset features are ranked cross-sectionally each date to [−1, 1].
- **Walk-forward.** One fit per execution year. Training rows are all sessions from 2000-01-03 whose label ended at least 5 sessions before the fold's first signal (purge + embargo). The windows are expanding: 42,768 training rows for 2019, rising to 58,608 for 2026.
- **Models.**
  - Equal weight: the constant model.
  - 12-1 momentum: the primary baseline.
  - Low volatility.
  - Ridge, with α from {0.1, 1, 10, 100, 1000}.
  - XGBoost: depth {2, 4} × trees {100, 400} × min_child_weight {20, 200}; learning rate 0.05, subsample 0.8, colsample 0.8, one thread, seed 2026.
- **Selection.** The highest mean validation IC over 107 signals (2009-12-31 … 2018-10-31), with no test-period data. The result, ridge α = 1000 and XGBoost depth 4 / 400 trees / min_child_weight 200, was committed (`aaedb7a`) before the test stage (`857a99b`). The test stage refuses to run on real data unless the selection file is committed and unchanged.
- **Backtest.** Weights drift daily on open-to-open total returns. Turnover = Σ|w_target − w_drifted|, including the initial purchase. Cost = turnover × 5 bps. Cash earns 0, and there is no leverage. The engine reproduces hand-calculated examples exactly (`tests/test_backtest.py`).
- **Inference.** Circular block bootstrap over months (6-month blocks, 10,000 replicates, seed 2026). Model and baseline are paired month by month.

## 5. Results

### 5.1 Signal quality

![Model comparison](figures/fig1_model_comparison.svg)

None of the four scoring rules has a test-period mean IC distinguishable from zero.

- **Ridge** has the highest point estimate (+0.045). Its naive t-statistic is 1.08, and its IC was positive in 54 % of months.
- **XGBoost** (+0.002) and **momentum** (−0.001) are at zero.
- **Top-3 hit rates.** The share of the three selected ETFs that beat the cross-sectional median is 44.6–44.9 % for the models and momentum, and 40.0 % for low volatility. A random choice gives 4/9 = 44.4 %.

![Rolling IC](figures/fig4_rolling_ic.svg)

The rolling IC moves between about −0.3 and +0.25 with no persistent sign for any model. That is the expected behaviour of a near-zero signal measured on nine assets.

- **By execution year:**
  - XGBoost ranged from −0.21 (2023) to +0.13 (2025).
  - Ridge ranged from −0.21 (2020) to +0.21 (2026) and was positive in each of 2024–2026; its 2023–2026 subperiod IC is +0.099.
  - Momentum was positive in 2019–2022 (+0.050) and negative in 2023–2026 (−0.052).

  These are descriptive patterns, not evidence.

### 5.2 Portfolios

![Cumulative returns](figures/fig2_cumulative_returns.svg)

Net growth of 1 from 2019-01-02 to 2026-12-01:

| Strategy | Growth of 1 |
|---|---:|
| 12-1 momentum | 3.65 |
| SPY | 3.35 |
| Ridge | 3.16 |
| Equal weight | 3.04 |
| XGBoost | 2.61 |

![Drawdowns](figures/fig3_drawdowns.svg)

Both ML portfolios had deeper drawdowns (−42 %, in March 2020) than momentum (−28 %) or equal weight (−34 %). They also had higher volatility (about 21 % vs 17–18 %). Concentrating in three ETFs chosen by a noisy signal adds risk without adding return.

### 5.3 Costs

![Costs](figures/fig5_costs.svg)

The ML models trade about three times as much as momentum: 7.2× and 6.6× one-way turnover per year, against 2.5×.

- **XGBoost** is below equal weight at every cost level, including zero.
- **Ridge** beats equal weight gross (16.46 % vs 15.13 %) but falls below it at 10 bps (14.92 % vs 15.08 %).
- **Momentum** keeps its point-estimate lead up to 25 bps (16.66 %).

Costs are not what makes ML lose to momentum here (it also loses gross), but they widen the gap.

### 5.4 Did ML improve over the baseline?

**No.** In the primary comparison, XGBoost minus 12-1 momentum:
- **Signal:** ΔIC = +0.003, 95 % CI [−0.100, +0.102].
- **Portfolio:** the mean monthly net return difference is **−0.30 %**, 95 % CI [−0.92 %, +0.32 %]; 83 % of bootstrap replicates are ≤ 0.

For ridge, ΔIC is +0.046 [−0.068, +0.158] and the monthly return difference is −0.07 % [−0.63 %, +0.48 %].

Under the rule fixed in protocol section 12, a negative point estimate for the return difference makes both outcomes **"no improvement"**. Neither interval excludes zero in either direction, so the data cannot say whether ML is slightly worse or slightly better. The data say only that there is no evidence it is better, and the point estimates lean towards worse after costs.

## 6. Robustness (all predeclared and exploratory)

![Robustness](figures/fig7_robustness.svg)

| Variant | XGBoost net | Ridge net | Momentum net | Equal weight net |
|---|---:|---:|---:|---:|
| Primary (monthly, 5 bps) | 12.91% | 15.69% | 17.82% | 15.11% |
| 10 bps / 25 bps | 12.10% / 9.71% | 14.92% / 12.65% | 17.53% / 16.66% | 15.08% / 15.00% |
| Quarterly rebalance (same monthly model) | 17.12% | 22.23% | 15.74% | 15.00% |
| Top-2 / Top-4 | 11.51% / 11.29% | 13.07% / 16.74% | 15.93% / 15.56% | 15.11% |
| Next-close execution | 14.86% | 15.73% | 17.46% | 14.92% |
| Rolling 5-year training window | 15.89% | 14.63% | – | 15.11% |
| h = 5, weekly | 13.12% | 15.64% | 16.98% | 14.28% |
| h = 63, quarterly | 14.47% | 20.41% | 15.74% | 15.00% |
| Long-short (top-3 / bottom-3) | −4.97% | 3.16% | 1.83% | 15.11% |
| XGBoost seeds 2026–2030 | 11.86–14.41% | | | |

What holds and what does not:

- **The primary conclusion is not sensitive to costs, top-k, execution timing, training window or training seed.**
  - XGBoost stays at or below equal weight in every monthly-rebalanced variant except the rolling window (+0.8 pp).
  - All five seeds (11.9–14.4 %) are below both equal weight and momentum. The seed IC range is +0.002 to +0.027.
- **Long-short portfolios lose money or barely break even for every model.** This is consistent with the near-zero ICs, because the long-only results mostly reflect market beta.
- **The only exploratory signal worth noting is ridge at longer horizons.**
  - Holding ridge's monthly picks for a quarter gave 22.2 %.
  - Retraining ridge on the 63-session label gave a quarterly IC of +0.161, with a bootstrap 95 % CI of [+0.091, +0.237] over 31 quarters, and a 20.4 % net return.

  This is **not** a finding. It is one of about 50 model × variant cells. Only 31 quarterly observations underlie it. The 63-session model shares most of its data with the monthly one. It was not part of any pre-registered comparison. It is a hypothesis for a new pre-registered test on data not used here.
- **Subperiods.**
  - Momentum's lead comes from 2019–2022 (20.5 % vs 15.2 % for equal weight). In 2023–2026 it was 15.1 % vs 14.9 %.
  - Ridge did better in 2023–2026 (17.6 %) than in 2019–2022 (13.8 %).
  - No model leads in both halves.

## 7. What did not work, and why

- **Validation selection was close to noise.** All 13 candidate configurations had validation ICs between −0.015 and +0.023 (SE ≈ 0.04).
  - XGBoost picked the most complex configuration (depth 4, 400 trees).
  - Ridge picked the largest α, at the boundary of the grid. Ridge rankings barely depend on α here: the validation IC was −0.015 at α ≤ 10 and −0.012 at 1000.
  - Low volatility had the best validation IC of any rule (+0.050) and the worst test IC (−0.032).

  Model selection by IC on 107 months of nine assets has little resolving power.
- **XGBoost's gain importance is dominated by the market-volatility feature (25 %), which is identical for all assets on a date.** It can affect the ranking only through interactions. The trees spent much of their capacity on regime splits that did not generalise ([figure 6](figures/fig6_feature_importance.svg); in-sample importance, not evidence of predictive value).
- **Regression accuracy.** XGBoost's demeaned-return predictions are worse than predicting zero (RMSE 0.0421 vs 0.0411; MAE 0.0301 vs 0.0293). Ridge is indistinguishable from a zero forecast, as expected with α = 1000.

## 8. Limitations

1. **Statistical power.** The SE of a mean monthly IC is about 0.04. The paired XGBoost − momentum IC difference has a bootstrap SE of 0.052 (CI width / 3.92). The minimum detectable difference at 80 % power and two-sided 5 % is therefore 2.8 × 0.052 ≈ 0.14. Monthly return-difference intervals are about ±0.6 %. Small but economically meaningful edges, an IC of 0.02–0.05, cannot be confirmed or excluded.
2. **Universe.** Nine assets, chosen with hindsight (they all survived). Their composition changed: the XLRE carve-out in 2016, and the 2018 GICS change that moved internet and media stocks out of XLK and XLY into XLC, which is excluded. Results may not transfer to single stocks, other asset classes or crypto.
3. **Data.** A free, unaudited, non-point-in-time vendor that cannot be redistributed. A re-download may not match the recorded hash.
4. **Execution model.** Fills at the open price at a fixed 5 bps (stressed to 25 bps). There is no opening-auction modelling, market impact, capacity or tax. Cash earns 0 %, so Sharpe ratios use rf = 0 and overstate risk-adjusted returns equally for all strategies. Long-short ignores borrowing costs.
5. **Annualisation.** About 8 years of daily data. Annualised returns and Sharpe ratios are point estimates with wide uncertainty, and portfolio-level statistics other than the paired monthly differences have no confidence intervals.
6. **Scope of models.** One linear and one tree model, 16 price/volume features, one label definition. No fundamentals, flows, sentiment, alternative data or ensembling.
7. **Post-hoc items.** Amendment A1 lists six implementation or reporting changes. Three were made after the test run (turnover reporting, IC-by-year grouping, float formatting). None alters the decision inputs, which were verified byte-identical.

## 9. Future work

- **Pre-register the ridge 63-session hypothesis** (section 6) and test it on data not used here: a later period, or a different but comparable universe such as country or style ETFs.
- **Increase power.** Use a larger cross-section (for example 50–100 liquid ETFs or the S&P 500 constituents, with point-in-time membership) to shrink the IC standard error.
- **Reduce turnover by construction.** Add a turnover penalty or a no-trade band, and blend the score with existing holdings. Make the cost model part of the objective.
- **Use a licensed point-in-time data source**, for example CRSP or vendor feeds with constituent histories. Model opening-auction fills explicitly.
- **Add a model-confidence or calibration layer** before any capital allocation. Report capacity and implementation shortfall.

## 10. Reproducibility

See the README, "Reproduce", for the exact commands, PowerShell and bash. In summary:
- `signallab verify-results` checks every result file's hash and regenerates the evaluation and summary tables byte-for-byte from the saved predictions and backtests. It needs no market data.
- With the re-downloaded panel matching the recorded hash, it also re-runs all 16 backtest variants.
- `--refit` re-trains the primary walk-forward; the predictions were byte-identical on the original machine.
- The test suite (116 tests) runs offline on synthetic fixtures. They include a planted-signal positive control and a pure-noise negative control.

*This is research software and a simulated backtest. It is not investment advice and does not represent live or production trading.*
