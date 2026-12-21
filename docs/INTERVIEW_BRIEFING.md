# Interview briefing: SignalLab

Talking points grounded in what the code and the committed results actually show. Numbers are from `results/` (test period 2019-01-02 to 2026-12-01, 95 monthly decisions, 5 bps one-way unless stated). Everything is a **simulated backtest**. Do not describe any of it as live or production trading.

---

## 45-second version

> I wanted to test a claim I see a lot: that tree models on price features beat simple factor rules. I built a research pipeline that ranks the nine sector SPDR ETFs each month. It trades at the next open and charges costs on actual turnover. I froze a protocol before looking at results, chose hyperparameters only on 2010 to 2018, and committed that choice before running 2019 to 2026. The answer was no. XGBoost's IC was no better than 12-1 momentum's, and its net return was 0.3 % a month lower, with an interval spanning zero. It also traded three times as much. The part I'm proudest of is the audit trail. Leakage tests perturb future prices and check that past predictions don't move. A `verify-results` command re-derives every reported number from saved predictions. The honest limitation is power: with nine assets and 95 months, I can rule out a large ML edge, not a small one.

## 2-minute version

**The question.** Do ML models give better out-of-sample *ranking* signals than simple quantitative baselines, after costs? I picked a deliberately clean setting: nine sector ETFs with continuous history since 1998, and monthly rebalancing into the top three.

**What I built.**
- *Data.* Yahoo data comes in through `yfinance` with SHA-256 provenance. I build total-return indices myself from split-adjusted prices and ex-date dividends, and cross-check them against Yahoo's adjusted close.
- *Features.* Sixteen features: momentum, volatility, moving-average distance, drawdown, volume change, market-relative strength. Each has a declared lookback.
- *Training.* Annual walk-forward retraining with purge and embargo, because the 21-day labels overlap.
- *Models.* Ridge and XGBoost against an equal-weight constant, 12-1 momentum and low volatility.
- *Backtester.* Daily, with weight drift. Costs are charged on Σ|Δw|, and it reproduces hand-worked examples exactly.

**What protects the result.**
- The protocol, including the decision rule, was committed before any analysis.
- The validation selection was committed before the test run. The code refuses to run the test stage on real data if that file isn't committed and unchanged.
- Tests show that perturbing the future leaves past features and predictions bit-identical.
- Positive and negative synthetic controls show the pipeline finds a planted signal and doesn't invent one from noise.

**What it found.**
- *Signal.* XGBoost's IC difference versus momentum was +0.003, with a 95 % interval from −0.10 to +0.10. Its net monthly return difference was −0.30 %.
- *Ridge* was slightly better on IC, +0.046, but still negative on returns.
- *The baseline itself* had no signal in this period. Nothing beat equal weight significantly.
- *The robustness checks* agree: five XGBoost seeds all trail equal weight. The only interesting pattern was ridge at a quarterly horizon, and I treat that as a hypothesis, not a result.

## 5-minute version (structure)

1. **Motivation (30 s).** Most backtests fail through leakage, test-set tuning or ignored turnover. Show that I design against those failures first.
2. **Design (90 s).**
   - *Timing.* Signal at the month-end close, execution at the next open. The label is the open-to-open total return over the next 21 sessions, demeaned across the nine ETFs.
   - *Purging.* A training row dated *s* is eligible only if its label ended at least 5 sessions before the fold's first decision: `s + 22 ≤ cutoff − 5`.
   - *Windows.* Expanding, with 42,768 training rows in 2019, growing to 58,608 in 2026.
   - *Preprocessing.* Cross-sectional ranks are computed per date, so they need no training statistics. Ridge standardisation uses training rows only.
   - *Selection.* By mean IC on 107 validation months, with ties going to the simpler model.
3. **Results (90 s).**
   - Walk through figure 1: the IC intervals all cross zero.
   - Then the portfolio table: momentum 17.8 %, equal weight 15.1 %, ridge 15.7 %, XGBoost 12.9 %.
   - Then costs: one-way turnover is 7.2× for XGBoost against 2.5× for momentum, and at 25 bps XGBoost falls to 9.7 %.
   - The decision: "no improvement" under the predeclared rule.
4. **What I learned (60 s).**
   - *Selection was noise.* Validation ICs spanned −0.015 to +0.023, so selection was essentially random. Low volatility looked best in validation and was worst in test.
   - *Power is the binding constraint.* A monthly IC on nine names has an SD of about 0.4.
   - *XGBoost spent its capacity on regime features.* A quarter of its gain went to market volatility, which is the same for every asset on a date and can only matter through interactions.
5. **Next steps (30 s).**
   - A larger point-in-time cross-section, to get power.
   - Turnover-aware portfolio construction.
   - A pre-registered test of the ridge long-horizon pattern on data not used here.
   - Licensed data.

---

## Ten hard questions, with grounded answers

**1. "How do you know there's no look-ahead?"**
Three layers.
- *By construction.* Every feature is a backward rolling window on the close total-return index. The label starts at the *next* open.
- *Training eligibility.* Each fold trains only on rows whose label ended 5 sessions before its first signal.
- *By test.* `tests/test_leakage.py` multiplies all prices after a cut-off by random shocks and changes volume. It then asserts that features, model inputs and labels dated before the cut-off are bit-identical. It also asserts that walk-forward predictions from a fold trained before the cut-off are bit-identical, while later predictions do change. The saved results are also checked: in every fold, `max_train_label_end < cutoff` (`tests/test_committed_results.py`).

**2. "Your labels overlap. Doesn't that inflate your statistics?"**
Overlap matters for training (hence the purge) and for inference. I never treat daily rows as independent. Inference uses one observation per month: the IC on the rebalance date, or the net return over the holding period. On top of that, a circular block bootstrap with 6-month blocks keeps serial dependence. The naive t-statistic is reported only for context.

**3. "Why should I believe the hyperparameters weren't tuned on the test set?"**
- The git history shows the order: protocol `bfaaaeb`, then selection `aaedb7a`, then test results `857a99b`.
- `load_selection` checks that `configs/selected_hyperparameters.toml` is tracked and unchanged, and that its recorded config hash matches the research config.
- The committed test predictions are checked against the frozen hyperparameters fold by fold.
- I re-ran the validation stage into a separate folder, and it reproduced the committed selection file byte for byte.

**4. "XGBoost lost. Did you just tune it badly?"**
Possibly. The grid is small (8 configurations) and was fixed in advance. But validation ICs for all 13 ML configurations were within ±0.025 of zero, against a standard error of about 0.04. No setting in that grid showed a reliable signal to select. Five training seeds gave net returns of 11.9–14.4 %, all below equal weight. Searching the grid harder on the same 107 months would mostly fit noise. That is exactly the failure mode the protocol exists to prevent.

**5. "Your momentum baseline had zero IC. Isn't that suspicious?"**
It is plausible. Sector momentum is known to be weak and episodic. Here it worked in 2019–2022 (subperiod IC +0.050) and reversed in 2023–2026 (−0.052). Its portfolio still had the best point estimate (17.8 %) because of a few large months: 2019–2022 at 20.5 %, against 15.2 % for equal weight. With a zero IC, I treat that as luck plus sector beta, not skill. Its 95 % interval against equal weight spans zero (+0.18 %/month, −0.16 to +0.52).

**6. "How exactly are costs computed?"**
- At each rebalance, turnover = Σ|w_target − w_drifted| over the nine ETFs, including the initial purchase.
- Cost = turnover × 5 bps × equity, deducted at the execution open.
- Between rebalances, weights drift with returns. On the execution session, the old weights earn the overnight move, and the new weights start from that open, so nothing is double-counted.
- `tests/test_backtest.py` reproduces a two-asset drift-and-rebalance example to 1e-15 and checks that costs scale linearly with bps.
- I report one-way turnover (Σ|Δw|/2) and the traded notional separately. Mixing them up is a common reporting error, and I caught it in my own first run. It is disclosed in amendment A1.

**7. "What is the minimum effect you could have detected?"**
The paired IC difference has a bootstrap standard error of about 0.052, so the 80 %-power minimum detectable difference is about 0.14. A realistic cross-sectional edge is an IC of 0.02–0.05, far below that. So this result says "no large edge", not "no edge". The fix is breadth: more assets per date shrink the IC's standard deviation roughly with the square root of the number of names.

**8. "Why use Yahoo data, and what's wrong with it?"**
It is free and accessible for a prototype, and the task needed only liquid ETFs. Its problems:
- it is not point-in-time;
- it can be revised;
- its adjusted close is back-adjusted;
- it cannot be redistributed.

My mitigations:
- I build total return myself from split-adjusted prices and dividends;
- I store hashes rather than data;
- I report quality issues instead of patching them (for example, the XLRE carve-out appears as a 1.231 "split" of XLF);
- `verify-results` skips the backtest recomputation if a re-download doesn't match the recorded hash.

I also disclose that `yfinance` needed a non-default TLS profile to connect from my machine.

**9. "What does the feature importance tell you?"**
Little about prediction. It is in-sample gain on the training folds, and the test IC is zero. The interesting part is diagnostic: about 25 % of XGBoost's gain went to market volatility, which has the same value for all nine assets on a date. It can only change rankings through interactions. So the trees learned regime-conditional rules that didn't generalise. That is one reason the ML portfolios turned over three times as much.

**10. "If you joined us, how would you take this to production?"**
I wouldn't take *this signal* to production: the evidence says it has no edge. I would take the *machinery*:
- point-in-time data contracts with hashes;
- a feature registry with availability rules and leakage tests;
- walk-forward training with purge and embargo;
- a locked selection-then-test workflow;
- a backtester with explicit execution timing;
- an audit command in CI.

Before any capital, I would want a licensed point-in-time feed, a much broader universe, turnover-aware construction, implementation-shortfall measurement against live fills, and paper trading. I have built research and backtesting software. I haven't run a live trading system, and I'd say so.

---

## Facts to have ready

- 7,041 sessions; 9 ETFs + SPY; 16 features; 107 validation months; 95 test months; 116 tests.
- Selected: ridge α = 1000; XGBoost depth 4, 400 trees, min_child_weight 200, learning rate 0.05.
- Primary result: XGBoost − momentum ΔIC +0.003 [−0.100, +0.102]; ΔRet −0.30 %/month [−0.92, +0.32]. Outcome: no improvement.
- Net annualised returns: XGBoost 12.91 %, ridge 15.69 %, momentum 17.82 %, low volatility 9.87 %, equal weight 15.11 %, SPY 16.55 %.
- One-way turnover per year: 7.2× / 6.6× / 2.5× / 2.3× / 0.2×.
