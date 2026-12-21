# SignalLab: do ML ranking signals beat simple baselines after costs?

**Ikram Gafai** · Reproducible ML research and backtesting · sector ETFs · Python, XGBoost, scikit-learn

**Question.** Do machine-learning models using historical price, momentum and volatility information give useful out-of-sample ranking signals beyond simple quantitative baselines, after realistic trading costs?

**Why it matters.** Many published and in-house backtests show ML beating simple factor rules. Many of those results come from look-ahead in features or labels, from tuning on the test period, or from ignoring turnover. This repository asks the question under a protocol that was frozen before any test-period evaluation. It is designed to make those failure modes visible.

**What I built.** A complete, tested research pipeline:
- checksum-verified data acquisition with explicit total-return construction;
- 16 point-in-time features, each with a declared availability rule and leakage tests;
- annual walk-forward training with purge and embargo, with hyperparameters chosen on 2010–2018 only and committed before the 2019–2026 test was unlocked;
- a transparent next-open backtester that reproduces hand calculations exactly;
- block-bootstrap inference;
- a `verify-results` command that re-derives every reported number from saved artefacts.

**Verified finding: ML did not improve over the baseline.** Over the untouched test period (95 monthly rebalances, 2019–2026, net of 5 bps one-way), each model was compared with 12-1 momentum:

| | XGBoost (primary) | Ridge |
|---|---|---|
| Mean IC difference [95% CI] | **+0.003** [−0.100, +0.102] | **+0.046** [−0.068, +0.158] |
| Mean monthly net return difference [95% CI] | **−0.30 %** [−0.92, +0.32] | **−0.07 %** [−0.63, +0.48] |
| Pre-registered outcome | **no improvement** | **no improvement** |

Annualised net returns: XGBoost 12.9 %, ridge 15.7 %, momentum 17.8 %, equal weight 15.1 %, SPY 16.6 %. The ML portfolios traded about three times as much as momentum.

**Key limitation.** Nine assets and 95 months give little statistical power. The smallest IC difference this design can reliably detect is about 0.14. The result rules out a large ML advantage here; it does not rule out a small one. It is also a **simulated backtest on free, non-point-in-time Yahoo data**, not live trading.

**Reproduce / audit:**
1. `pip install -r requirements-lock.txt && pip install -e . --no-deps`
2. `signallab verify-results` (no market data needed).

Full commands are in [section 5](#5-reproduce).

**[Research report](reports/RESEARCH_REPORT.md)** · **[One-page evidence summary (PDF)](reports/evidence_summary.pdf)** · [Protocol](docs/RESEARCH_PROTOCOL.md) · [Results tables](results/summary/results_tables.md) · [Data](docs/DATA.md) · [Audit](docs/TECHNICAL_AUDIT.md)

---

## 1. Results

<p align="center"><img src="reports/figures/fig1_model_comparison.svg" width="900" alt="Mean test IC with 95% bootstrap intervals for XGBoost, ridge, momentum and low volatility; annualised net returns of the top-3 portfolios and benchmarks."></p>

*Figure 1. Left: no scoring rule has a test-period IC distinguishable from zero. Right: annualised net returns of the top-3 portfolios. Simulated backtest.*

<p align="center"><img src="reports/figures/fig2_cumulative_returns.svg" width="900" alt="Cumulative net equity 2019-2026 for XGBoost, ridge, momentum, equal weight and SPY."></p>

*Figure 2. Net growth of 1 from 2019-01-02 to 2026-12-01: momentum 3.65, SPY 3.35, ridge 3.16, equal weight 3.04, XGBoost 2.61. Simulated backtest.*

| Test period, net of 5 bps | Ann. return | Volatility | Sharpe (rf = 0) | Max drawdown | One-way turnover / yr | Cost drag / yr |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 12.91 % | 20.87 % | 0.69 | −42.3 % | 7.2× | 0.81 % |
| Ridge | 15.69 % | 21.11 % | 0.80 | −42.6 % | 6.6× | 0.77 % |
| 12-1 momentum (baseline) | 17.82 % | 18.22 % | 0.99 | −28.4 % | 2.5× | 0.29 % |
| Low volatility (baseline) | 9.87 % | 14.88 % | 0.71 | −26.8 % | 2.3× | 0.26 % |
| Equal weight, 9 ETFs (benchmark) | 15.11 % | 17.32 % | 0.90 | −34.5 % | 0.2× | 0.03 % |
| SPY buy & hold | 16.55 % | 18.35 % | 0.93 | −32.1 % | 0.1× | 0.01 % |

None of these portfolios' monthly net returns beats equal weight with a 95 % interval excluding zero. Even the baseline had no signal in this period: momentum's mean test IC was −0.001.

<p align="center"><img src="reports/figures/fig5_costs.svg" width="900" alt="Annualised net return against one-way cost from 0 to 25 bps, and turnover and cost drag at 5 bps."></p>

*Figure 3. Costs widen the gap. Ridge beats equal weight gross but not at 10 bps; XGBoost is below it at every cost level.*

<p align="center"><img src="reports/figures/fig7_robustness.svg" width="900" alt="Annualised return minus equal weight across ten predeclared robustness variants for XGBoost, ridge and momentum."></p>

*Figure 4. Predeclared robustness variants (exploratory). The XGBoost conclusion holds across costs, top-k, execution timing and seeds 2026–2030 (11.9–14.4 %). One exploratory pattern, ridge at longer horizons (quarterly IC +0.16 over 31 quarters), is flagged in the report as a hypothesis for a new test, not a finding.*

More figures: [drawdowns](reports/figures/fig3_drawdowns.svg), [rolling IC](reports/figures/fig4_rolling_ic.svg), [feature importance (with caveats)](reports/figures/fig6_feature_importance.svg).

## 2. Design decisions that matter

**1. Protocol before results.** The [research protocol](docs/RESEARCH_PROTOCOL.md) was committed before any data was analysed (`bfaaaeb`). It fixes the universe, period, features, label, folds, costs, baselines, metrics, robustness list and the decision rule. The validation-stage selection was committed (`aaedb7a`) before the test stage ran (`857a99b`). On real data, `train --stage test` refuses to run unless that selection file is committed and unchanged. Every later change is listed as an amendment, with its timing.

**2. Time-safe learning.**
- **Execution.** Signals use the close of *t*; trades happen at the open of *t+1*.
- **Labels.** Labels are forward open-to-open returns from that execution.
- **Training eligibility.** A training row is eligible only if its 22-session label window ended at least 5 sessions before the fold's first decision.
- **Leakage tests.** The tests perturb all prices after a cut-off and assert that every earlier feature, and every prediction from folds trained before it, is bit-identical. They also assert that later predictions do change, so the test has power.

**3. Costs and turnover in the core comparison, not as an afterthought.** The primary decision uses net returns. Turnover counts the initial purchase and the drift between rebalances. The cost sweep (0–25 bps) is predeclared.

**4. Honest uncertainty.** Months are the unit of inference, with a circular block bootstrap (6-month blocks) and differences paired by month. Bootstrap intervals are reported for the mean IC and for the paired monthly differences. Annualised figures are labelled as point estimates.

**5. Plain models, justified.** Ridge and XGBoost. Deep learning is excluded: with about 50,000 heavily overlapping training rows and 16 features, nothing suggests it would add signal rather than variance.

## 3. Architecture

```mermaid
flowchart LR
    A["prepare-data<br/>yfinance → data/raw (write-once)<br/>+ provenance.json (SHA-256)"] --> B["process<br/>common calendar, blocking checks,<br/>explicit total-return indices"]
    B --> C["validate-data<br/>quality report<br/>results/data_quality"]
    B --> D["build-features<br/>16 point-in-time features<br/>+ forward labels"]
    D --> E["train --stage validation<br/>2010-2018 walk-forward<br/>→ selected_hyperparameters.toml"]
    E -- "commit (lock)" --> F["train --stage test<br/>2019-2026 walk-forward<br/>predictions per model"]
    F --> G["backtest<br/>next-open execution, drift,<br/>turnover × bps costs"]
    F --> H["evaluate<br/>IC, hit rates, block bootstrap,<br/>pre-registered decision"]
    G --> H
    H --> I["report<br/>figures + tables from saved files"]
    G --> J["verify-results<br/>hashes + byte-identical recomputation<br/>(+ optional refit)"]
    H --> J
```

| Package | Responsibility |
|---|---|
| `signallab.data` | acquisition (`acquire.py`), raw → processed panel and total returns (`process.py`), synthetic fixtures (`synthetic.py`) |
| `signallab.validation` | non-blocking data-quality checks and report |
| `signallab.features` | feature registry with lookbacks, cross-sectional ranks, labels |
| `signallab.models` | baselines, ridge, XGBoost (`estimators.py`); schedules, folds, purge/embargo, walk-forward (`walkforward.py`) |
| `signallab.backtesting` | weights from scores (`portfolio.py`), daily engine with guards (`engine.py`) |
| `signallab.evaluation` | metrics, block bootstrap, results audit (`verify.py`) |
| `signallab.reporting` | figures and tables from saved results |
| `signallab.pipeline` / `signallab.cli` | orchestration and the `signallab` command |

## 4. Data and provenance

- **Source.** Yahoo Finance daily bars for XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY and SPY, through `yfinance` 1.9.0. Collected 2026-12-21. 7,041 common sessions, 1998-12-22 to 2026-12-18.
- **Not committed.** Yahoo's terms do not permit redistribution, so price files are not in the repository. Their SHA-256 hashes, row counts and the processed-panel hash are in [`results/data_quality/`](results/data_quality).
- **Total return.** Built from split-adjusted prices plus ex-date dividends. It matches Yahoo's adjusted close to a median of 1.5e-7 per day.
- **Quality findings.**
  - The 2016 XLRE carve-out, which Yahoo records as a 1.231 "split" of XLF.
  - 2-for-1 splits on five funds in December 2025.
  - One stale zero-volume bar (XLI, 1999).
  - Three calendar gaps, all of them known market closures.

  Nothing was silently repaired. Details: [`docs/DATA.md`](docs/DATA.md).

## 5. Reproduce

Requirements: Python 3.11, Git, a CPU. The reported run used Windows 11, Python 3.11.3, XGBoost 3.2.0 (one thread) and the exact environment in [`requirements-lock.txt`](requirements-lock.txt). Everything except `prepare-data` runs offline.

**Install, Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
```

**Install, Linux/macOS bash:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
```

**Audit the committed results (no market data needed).** These commands are the same in PowerShell and bash, with the virtual environment active.

```bash
signallab verify-results
pytest -q
```

`verify-results` does three things:
- checks the SHA-256 of all committed result files;
- regenerates the evaluation (IC series, bootstrap intervals, decision) and the summary tables from the saved predictions and backtests;
- requires the regenerated files to be byte-identical.

The test suite (116 tests) runs offline on synthetic fixtures. Tests that need the real panel are skipped without it.

**Re-run the study from scratch.** Same commands in both shells:

```bash
python -m pip install yfinance==1.9.0
signallab prepare-data                    # add --yf-impersonate safari if yfinance's default connection times out
signallab validate-data
signallab build-features
signallab verify-results --refit          # if your panel hash matches the recorded one: re-runs backtests and the primary refit
```

To reproduce every stage into a separate folder rather than auditing, run the commands below. The validation stage writes its selection to a separate file, which must come out identical to the committed one. The test stage then runs with the committed selection: on real data it refuses an uncommitted one.

```bash
signallab --results-dir rerun_results --selection-file rerun_results/selected_hyperparameters.toml train --stage validation
git diff --no-index configs/selected_hyperparameters.toml rerun_results/selected_hyperparameters.toml
signallab --results-dir rerun_results train --stage test
signallab --results-dir rerun_results backtest
signallab --results-dir rerun_results evaluate
git diff --no-index --stat results/evaluation rerun_results/evaluation
```

If Yahoo has revised its history since 2026-12-21, the panel hash will differ, and results can differ slightly. `verify-results` reports that rather than failing silently.

On 21 December 2026 this full re-run, from the downloaded panel, reproduced the committed selection file, every prediction CSV, every backtest file and every evaluation file byte for byte.

**Rebuild the one-page evidence summary and audit its numbers** (needs the `paper` extra):

```bash
python reports/build_summary.py     # compiles reports/evidence_summary.typ; checks 1 page, A4, metadata
python reports/check_numbers.py     # every number in the PDF text must trace to results/ or configs/
```

**Offline end-to-end demo on synthetic data** (clearly labelled fixtures; never used for results):

```bash
signallab --data-dir demo/data --results-dir demo/results --reports-dir demo/reports --selection-file demo/sel.toml prepare-data --synthetic --signal-strength 1.0
signallab --data-dir demo/data --results-dir demo/results --reports-dir demo/reports --selection-file demo/sel.toml build-features
signallab --data-dir demo/data --results-dir demo/results --reports-dir demo/reports --selection-file demo/sel.toml train --stage validation
signallab --data-dir demo/data --results-dir demo/results --reports-dir demo/reports --selection-file demo/sel.toml train --stage test --allow-uncommitted-selection
```

## 6. Testing

`pytest -q` runs 116 tests in about 50 s on a laptop CPU. CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs Ruff (lint and format), mypy, the tests and `verify-results` on Python 3.11. The first CI run on Ubuntu passed: 113 tests passed and 3 skipped, because they need the downloaded panel. `verify-results` regenerated the evaluation byte-identically to the Windows outputs. Locally on Windows, with the panel, all 116 pass. The tests cover:

- **Leakage:**
  - future price and volume perturbations leave all earlier features, labels and earlier-fold predictions bit-identical;
  - a single-session spike changes no earlier feature;
  - training masks satisfy purge and embargo.
- **Backtester:**
  - hand-calculated examples (drift, rebalancing, costs, cash, long-short) are reproduced exactly;
  - guards reject same-bar execution, misaligned or unordered weights, NaN weights, leverage, signals outside the calendar and missing prices;
  - per-period returns compound back to equity.
- **Data:**
  - total-return arithmetic;
  - timezone normalisation;
  - blocking checks;
  - hash tampering detection;
  - deterministic processing.
- **Controls:**
  - a planted-signal synthetic run must be detected (positive control);
  - a pure-noise run must not be reported as an improvement (negative control).
- **Integrity:**
  - the test stage is locked without a committed selection;
  - a selection from another configuration is rejected;
  - committed results use the frozen hyperparameters, cover the protocol window and contain no raw prices.

## 7. Limitations and disclaimers

- **This is a simulated backtest on free vendor data.** It is not live trading, not investment advice, and not evidence of production trading experience. Fills at the open with a fixed bps cost are an approximation.
- **Low power.** See above. Nine assets were chosen with hindsight, and their composition changed (XLRE in 2016, the 2018 GICS change and XLC).
- **No risk-free rate.** Sharpe ratios use rf = 0, and cash earns 0 %. Long-short ignores borrowing costs.
- **Implementation choices after the freeze.** Six implementation or reporting choices made after the protocol freeze, three of them after the test run, are disclosed in [protocol amendment A1](docs/RESEARCH_PROTOCOL.md#amendments). None changes the decision inputs.
- **Full list.** [`reports/RESEARCH_REPORT.md` §8](reports/RESEARCH_REPORT.md#8-limitations) and [`docs/TECHNICAL_AUDIT.md`](docs/TECHNICAL_AUDIT.md).

## Licence

Code: MIT (see [`LICENSE`](LICENSE)). Market data is not included and remains subject to its provider's terms.
