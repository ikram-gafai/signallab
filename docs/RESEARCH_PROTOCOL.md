# SignalLab research protocol (v1)

**Frozen on 21 Dec 2026, before any test-period evaluation.** No model has been fitted, no hyperparameter selected and no prediction made for any date in the test period (sessions from 2019-01-02 onward). The machine-readable form is [`configs/research.toml`](../configs/research.toml); `tests/test_config.py` asserts that the two agree. Any later change is recorded as a dated amendment at the end of this file, and the original text stays as written.

## 1. Question and hypotheses

**Research question.** Do machine-learning models using historical price, momentum and volatility information provide useful out-of-sample *ranking* signals beyond simple quantitative baselines, after accounting for realistic trading costs?

The question is about **cross-sectional ranking**: on each rebalance date, order nine sector ETFs by expected next-month return and hold the top three. It is not about market timing.

- **H1 (primary, confirmatory).** XGBoost ranks the universe better than 12-1 momentum, both as a signal (mean Spearman IC) and as a portfolio (top-3, long-only, net of 5 bps one-way costs).
- **H2 (secondary, confirmatory).** The same comparison for ridge regression against 12-1 momentum.
- **H3 (descriptive).** Any of the signals (models or baselines) adds net-of-cost value over an equal-weight portfolio of the nine ETFs.

A negative or inconclusive answer is an acceptable outcome and is reported as such.

## 2. Universe (static, predeclared)

| Ticker | Sector SPDR | Role |
|---|---|---|
| XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY | Materials, Energy, Financials, Industrials, Technology, Consumer Staples, Utilities, Health Care, Consumer Discretionary | Tradable universe |
| SPY | S&P 500 ETF | Market reference (features) and buy-and-hold benchmark. Never traded by a model. |

**Why this universe.** These nine ETFs have traded continuously since December 1998, are highly liquid, and together cover the S&P 500. That gives a long, consistent history with modest trading costs.

**Disclosed limitations of the selection:**
- *Hindsight.* The universe is chosen in 2026, knowing these funds survived and stayed liquid. No fund in this family has been delisted, so classic survivorship bias in the cross-section is small. Selection with knowledge of the outcome is still a bias.
- *Not point in time.* Fund holdings changed over time. The 2016 Real Estate carve-out (XLRE) removed REITs from XLF. The 2018 GICS change, with the XLC launch, moved large internet and media stocks out of XLK and XLY. XLRE (2015) and XLC (2018) are **excluded** because their histories start late. A static universe makes the features comparable over time, but the economic content of XLK, XLY and XLF changes at those dates.
- Nine assets is a small cross-section. With three held, a single fund's move dominates monthly results.

## 3. Data source and licensing

- **Source:** Yahoo Finance daily bars, accessed with the open-source `yfinance` library (v1.9.0). Request: `auto_adjust=False`, `actions=True`, start 1998-12-01, end 2026-12-19 (exclusive). The last session used is Friday 2026-12-18. Collected on 21 Dec 2026.
- **Fields:** Open, High, Low, Close, Volume, Dividends, Stock Splits and Adj Close. Yahoo's Open/High/Low/Close are split-adjusted but **not** dividend-adjusted. Adj Close is split- and dividend-adjusted.
- **Licensing.** Yahoo Finance data is provided for personal, non-commercial use. It is not a licensed research feed, and its terms do not allow redistribution. **Raw and processed price files are therefore not committed.** The repository commits the code to fetch them, their SHA-256 hashes, row counts and collection metadata. Saved results contain derived values only: model scores, 21-session forward returns at the 95 test rebalance dates, and strategy-level daily returns.
- **Reliability.** Yahoo data is unaudited. It can be revised, and back-adjusted series change whenever a new dividend is recorded. A later download can therefore differ from the one analysed here; `verify-results` reports such differences through the hashes. This is a prototype data source; production research would need a licensed, point-in-time vendor (e.g. CRSP, or exchange-sourced data).

## 4. Price handling and total return

- **Raw vs processed.** Raw vendor files are written once to `data/raw/` with provenance (`data/raw/provenance.json`: URL/library, request, collection time, rows, SHA-256). Processed panels in `data/processed/` are pure functions of the raw files, and their hashes are recorded too.
- **Total return is computed explicitly, not taken from Adj Close.** For each asset, the daily total-return factor on session *t* is computed separately for close and open prices:
  - close-to-close: `(Close_t + Div_t) / Close_{t-1}`;
  - open-to-open: `(Open_t + Div_t) / Open_{t-1}`;
  - `Div_t` is the cash dividend whose ex-date is *t*.

  A holder from the open (or close) of *t−1* is entitled to the dividend that goes ex on *t*. Chaining these factors gives total-return indices `TRc` and `TRo`. Yahoo's split-adjusted prices are used as given; splits found in the actions are listed in the data-quality report.
- **Cross-check.** The daily returns of `TRc` are compared with Yahoo Adj Close returns. The data-quality report gives the distribution of differences.
- **Calendar.** Yahoo timestamps (midnight America/New_York) are normalised to session dates. The analysis calendar is the intersection of sessions of all 10 tickers. A session missing for some tickers is reported and dropped.

## 5. Data-quality checks (reported, not silently fixed)

Checked:
- duplicate dates;
- missing values;
- non-positive prices;
- OHLC inconsistency (High < max(Open, Close) or Low > min(Open, Close));
- zero volume;
- stale closes (5 or more identical consecutive closes);
- extreme daily returns (|r| > 25 %);
- calendar gaps longer than 4 calendar days that are not on the list of known market closures (2001-09-11 to 14, 2012-10-29 to 30, and national days of mourning);
- the Adj Close cross-check.

Blocking failures (duplicates, non-positive prices, missing OHLC on a common session) stop the pipeline. Everything else is reported in `results/data_quality/` and left unchanged.

## 6. Features and information-availability rules

Every feature for date *t* uses only information available at the **close of session t**: prices, volume and dividends with dates ≤ *t*. Daily log returns come from the close total-return index `TRc`. `n` denotes sessions.

| Feature | Definition (asset *i*, date *t*) | Uses data from |
|---|---|---|
| `ret_1d` | log TRc[t]/TRc[t−1] | t−1 … t |
| `ret_5d` | log TRc[t]/TRc[t−5] | t−5 … t |
| `ret_21d` | log TRc[t]/TRc[t−21] | t−21 … t |
| `mom_63` | TRc[t]/TRc[t−63] − 1 | t−63 … t |
| `mom_126` | TRc[t]/TRc[t−126] − 1 | t−126 … t |
| `mom_12_1` | TRc[t−21]/TRc[t−252] − 1 (skips the last month) | t−252 … t−21 |
| `vol_21` | std of daily log returns over 21 n, ×√252 | t−21 … t |
| `vol_63` | same over 63 n | t−63 … t |
| `vol_ratio` | vol_21 / vol_63 | t−63 … t |
| `volume_chg` | log(mean Volume over 5 n / mean Volume over 63 n) | t−62 … t |
| `ma_dist_50` | TRc[t] / mean(TRc over 50 n) − 1 | t−49 … t |
| `ma_dist_200` | TRc[t] / mean(TRc over 200 n) − 1 | t−199 … t |
| `drawdown_252` | TRc[t] / max(TRc over 252 n) − 1 | t−251 … t |
| `rel_mom_63` | mom_63(i) − mom_63(SPY) | t−63 … t |
| `mkt_vol_21` | vol_21 of SPY (same for all assets on *t*) | t−21 … t |
| `mkt_ret_21` | ret_21d of SPY (same for all assets on *t*) | t−21 … t |

**Model inputs.** Asset-specific features (the first 14) are transformed on each date into cross-sectional ranks scaled to [−1, 1] across the nine assets. This uses only same-date data and no training statistics. The two market features enter as raw values. For ridge, all inputs are standardised with mean and SD estimated **on the training rows of each fold only**. Rows with any missing feature are dropped; they occur only before 2000.

**Leakage tests.** The test suite perturbs prices after a cut-off date in a synthetic panel. It asserts that every feature dated before the cut-off is bit-identical. For walk-forward predictions, it asserts that predictions are unchanged for every fold whose training cut-off and prediction dates precede the perturbation.

## 7. Label

For signal date *t* and horizon *h* = 21 sessions:

`y(i, t) = TRo(i)[t+1+h] / TRo(i)[t+1] − 1` — the open-to-open total return from the first possible execution (open of *t+1*) to the open *h* sessions later. The label is cross-sectionally demeaned on each date before training (the models predict relative return). Label end session: `e(t) = t+1+h`.

The backtest holds positions from one rebalance execution to the next, which is a calendar month of about 19–23 sessions. The fixed-*h* label is therefore close to, but not exactly, the realised holding period. Signal metrics use the label; portfolio metrics use the backtest.

## 8. Samples, splits and walk-forward scheme

- **Rebalance (signal) dates:** the last session of each calendar month. Training rows use **every session** from 2000-01-03 onward. The labels of consecutive rows overlap, which is why purging is required.
- **Folds.** One fit per execution year *Y*. Fold *Y* predicts the signal dates from the last session of December *Y−1* through the last session of November *Y*. Its training cut-off *c* is the fold's first signal date.
- **Purge + embargo.** A training row dated *s* is eligible only if its label end satisfies `e(s) ≤ c − 5 sessions`. That means `s + 22 ≤ index(c) − 5`, so the label was fully observed at least five sessions before the decision. Rows are never taken from after *c*. Windows are expanding (all eligible history from 2000-01-03).
- **Validation (model selection only):** execution years 2010–2018, signal dates 2009-12-31 … 2018-10-31. Any row whose label end falls in the test period (on or after 2019-01-02) is excluded from both training and validation scoring. That is why the 2018-11-30 signal is excluded.
- **Test (untouched):** execution years 2019–2026, signal dates 2018-12-31 … 2026-10-30 (95 monthly signals). Each test fold is trained on all eligible rows before its cut-off, using the hyperparameters frozen after validation. The code refuses to produce test predictions unless `configs/selected_hyperparameters.toml` exists. That file is written by the validation stage and committed before the test run.
- **No random splits and no shuffling across time.** No test-period data is used to choose any setting.

## 9. Models

| Model | Score on date *t* | Tuning (validation only) |
|---|---|---|
| `equal_weight` (constant / naive) | the same score for every asset → hold all nine equally | none |
| `momentum_12_1` (**primary baseline**) | raw `mom_12_1` | none |
| `low_vol` (second quantitative baseline) | −`vol_63` | none |
| `ridge` | linear prediction of the demeaned label from standardised inputs | α ∈ {0.1, 1, 10, 100, 1000} |
| `xgboost` (**primary model**) | gradient-boosted trees, squared error | max_depth ∈ {2, 4} × n_estimators ∈ {100, 400} × min_child_weight ∈ {20, 200}; fixed: learning_rate 0.05, subsample 0.8, colsample_bytree 0.8, hist, 1 thread, seed 2026 |

**Why XGBoost.** It is a strong, well-understood learner for small tabular problems. It captures non-linearities and interactions (e.g. momentum conditional on market volatility) that a linear model cannot, it is insensitive to monotone feature transforms, and it trains in seconds on a CPU. Deep learning is not used: with about 9 assets × 5,000 sessions of heavily overlapping labels and 16 features, there is no evidence it would add anything except variance.

**Selection rule.** The configuration with the highest mean Spearman IC over the validation signal dates wins. Ties within 0.001 go to the lower-complexity configuration: smaller depth, then fewer trees, then larger min_child_weight; for ridge, larger α.

## 10. Portfolio construction and execution

- **Timing.** The signal is computed after the close of signal date *t*. Trades execute at the **open of t+1**. A same-close fill is impossible by construction, and the backtester raises an error if a weight is dated on or before its signal.
- **Weights.** Long-only. The three highest-scoring assets get 1/3 each. Ties are broken by ticker in ascending order. Between rebalances, weights drift with returns.
- **Returns.** Positions are marked open-to-open on `TRo`. Each session contributes `Σ w_i r_i`, where *r* is the asset's open-to-open total return; dividends are included through `TRo`.
- **Costs.** At each rebalance, turnover = `Σ |w_target − w_drifted|`, including the initial purchase. Cost = turnover × 5 bps × equity, deducted at the execution open. There is no terminal liquidation charge (the same for every strategy), no borrowing and no leverage. Cash earns 0 %.
- **Benchmarks.** `equal_weight` (all nine at 1/9, rebalanced monthly with the same timing and costs) and SPY buy-and-hold (one entry cost).

## 11. Metrics

- **Signal**, per test signal date, then aggregated:
  - Spearman IC between the score and the label;
  - top-3 vs bottom-3 hit rate;
  - directional accuracy (whether a predicted above-median asset lands above the realised median);
  - for ridge and XGBoost, MAE and RMSE of the demeaned-return prediction against a zero forecast;
  - IC by calendar year and a rolling 12-month IC.
- **Portfolio** (daily equity, 252 sessions per year):
  - annualised geometric return;
  - annualised volatility;
  - Sharpe ratio with rf = 0 (disclosed; the same for all strategies);
  - maximum drawdown;
  - average annual one-way turnover;
  - annual cost drag (gross − net annualised return);
  - active return, tracking error and information ratio against `equal_weight`.
- **Uncertainty.** Circular block bootstrap over monthly observations: block length 6 months, 10,000 replicates, seed 2026, percentile 95 % intervals. It is applied to mean IC, to the paired monthly IC difference (model − baseline) and to the paired monthly net-return difference (model − baseline, and model − equal weight). With about 95 test months, intervals will be wide; annualised figures are point estimates from about 8 years and are reported with that caveat.

## 12. Interpretation criteria (decided now)

For H1 (and analogously H2), using the test period, net of 5 bps:

| Outcome | Condition |
|---|---|
| **ML improved over the baseline** | ΔIC = mean IC(model) − mean IC(momentum) > 0 with the 95 % CI lower bound > 0, **and** the mean monthly net-return difference of the top-3 portfolios > 0 with the 95 % CI lower bound > 0 |
| **Inconclusive** | Both point estimates favour the model, but either interval includes 0 |
| **No improvement** | Either point estimate ≤ 0 |

No result is described as a real trading result. Robustness checks can qualify the primary conclusion ("fragile", "cost-sensitive"), but they never replace it.

## 13. Robustness (predeclared; all exploratory and descriptive)

1. Costs of 0, 10 and 25 bps one-way.
2. Quarterly rebalancing (signals on quarter-end sessions only), using the same monthly-horizon predictions.
3. Horizon: *h* = 5 with weekly rebalancing (last session of each week) and *h* = 63 with quarterly rebalancing. The models are retrained with the hyperparameters selected for *h* = 21 and are **not re-tuned**.
4. Training window: rolling 5 years (1,260 sessions) instead of expanding.
5. Subperiods by execution date: 2019–2022 and 2023–2026 (split fixed at 2023-01-01).
6. XGBoost seeds 2027–2030 (training-randomness check).
7. Top-k = 2 and 4.
8. Long-short: +1/3 in the top 3 and −1/3 in the bottom 3. Shorting costs are ignored (disclosed).
9. Execution at the close of *t+1* instead of the open of *t+1*.

All variants are run and all are reported. None is used to select the primary configuration.

## 14. What this study cannot show

- A backtest is not live trading. Execution at the open price ignores queue position, auction dynamics and market impact beyond the assumed bps.
- There is no point-in-time constituent or fundamental data, and no corporate-action audit beyond Yahoo's.
- Nine assets and about 95 test months give low statistical power. A null result is weak evidence of *no* effect; it mainly shows that no large effect is visible.
- The results apply only to this universe, frequency and feature set.

## Amendments

**A1 — 21 Dec 2026, implementation and reporting notes (none changes the data, models, schedule, costs, metrics used for the decision, or the decision rule).** The protocol text above is unchanged. Each item gives its timing relative to the test-stage run (commit `857a99b`).

1. *Before the test run — data access.* `yfinance` could not connect with its default Chrome TLS profile on the collection machine. The download used its documented `session` argument with the Safari profile (`--yf-impersonate safari`). See `docs/DATA.md`.
2. *Before the test run — data-quality report.* 2006-12-29 → 2007-01-03 was added to the list of known closures (New Year plus the national day of mourning for President Ford, already covered by section 5). This changes a report label only.
3. *Before the test run — consistency guard.* The code asserts the validation and test signal windows stated in section 8 (2009-12-31 … 2018-10-31 and 2018-12-31 … 2026-10-30). Both held on the real calendar.
4. *After the test run — turnover reporting.* Section 11 asks for one-way turnover. The first run reported traded notional Σ|Δw| (buys + sells). Both are now reported: one-way = Σ|Δw|/2. Costs were always charged on Σ|Δw| at 5 bps per unit traded, as section 10 specifies.
5. *After the test run — IC by year.* IC by year now groups by execution year (the walk-forward fold), not by the calendar year of the signal. The first version created a one-month "2018" group.
6. *After the test run — number formatting.* Result JSON floats are written at 10 significant digits, so recomputation audits are byte-stable across platforms.

None of items 4–6 can change the primary outcome. The decision inputs (monthly IC series and monthly net period returns) were identical before and after: `verify-results` regenerates them from saved predictions.
