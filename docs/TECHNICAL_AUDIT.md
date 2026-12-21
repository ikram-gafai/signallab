# Technical audit

A self-audit of what this repository does and does not establish, written after the study was finished (21 December 2026). Each item is classed as follows:

- **Complete:** implemented, exercised by tests or by a command whose output was checked, and used to produce the committed results.
- **Prototype:** works and is used, but is simplified in a way that would matter at larger scale or with real money.
- **Unverified:** claimed or assumed, but not checked here.

## 1. Research integrity

| Item | Status | Evidence |
|---|---|---|
| Protocol frozen before analysis | Complete | Commit `bfaaaeb` adds `docs/RESEARCH_PROTOCOL.md` and `configs/research.toml` before any data code or results. |
| Validation-only hyperparameter selection | Complete | Commit `aaedb7a` freezes `configs/selected_hyperparameters.toml` using signals 2009-12-31 … 2018-10-31 only. `load_selection` refuses the test stage on real data unless the file is tracked, unmodified and matches the config hash. |
| Test stage run once, after the lock | Complete | Commit `857a99b`. There was no earlier test-period run: the commit order and the lock both make one impossible without a visible override. Synthetic runs exist only in temporary directories and tests. |
| Post-hoc changes disclosed | Complete | Protocol amendment A1 lists six items. The three made after the test run are reporting-only, and the decision inputs were re-checked byte for byte. |
| Decision rule applied as written | Complete | `pipeline.classify` implements the predeclared rule. `decision.json` records the rule text next to the outcome. |
| Absence of selective reporting | Complete as far as the repo shows | Every predeclared variant, all seeds and the exploratory checks are in `results/`. Unfavourable results (low-vol, XGBoost seeds, the validation-test reversal) are reported. A reader has to trust that no unreported study preceded the protocol commit. |

## 2. Data

| Item | Status | Evidence |
|---|---|---|
| Raw provenance (vendor, version, timestamp, hashes) | Complete | `results/data_quality/raw_provenance.json`, written once by `prepare-data`. |
| Processed panel hash | Complete | `processed_manifest.json`. `load_panel` refuses a panel whose hash differs. |
| Total-return construction | Complete | Built from split-adjusted prices plus dividends on open and close. A unit test cross-checks it against the vendor's adjusted close: zero difference on non-ex-dates and under 5 bp on ex-dates, because the vendor's convention is multiplicative. |
| Data-quality checks | Complete | Blocking checks (duplicate or unsorted dates, missing open or close, non-positive prices, negative dividends). The report also flags OHLC inconsistencies, zero-volume sessions, calendar gaps, split events, extreme returns and the TR vs adjusted-close gap. Known market closures are labelled. One warning remains (XLI zero volume on 1999-01-26). |
| Point-in-time correctness of the vendor data | **Unverified** | Yahoo data is not point-in-time and may be revised. Revisions to splits or dividends would change the panel hash, and that change would be detected but not explained. |
| Re-download reproducibility | **Unverified** | A future download may differ. `verify-results` then skips the backtest recomputation and says so; other checks still run from committed predictions. |
| Survivorship and universe choice | Prototype | Nine ETFs that all survived, chosen with hindsight. Composition changes (XLRE in 2016, XLC in 2018) are disclosed, not modelled. |

## 3. Features, labels and leakage

| Item | Status | Evidence |
|---|---|---|
| Backward-only features with declared lookbacks | Complete | `features/build.py` FEATURES registry. Each spec states its window and source column. |
| Perturb-the-future leakage test | Complete | `tests/test_leakage.py` changes prices and volumes after a cut-off. It asserts that earlier features, inputs and labels are bit-identical, and that predictions from a fold trained before the cut-off are bit-identical. |
| Purge and embargo | Complete | `training_mask` requires label end ≤ cutoff − 5 sessions. Committed results are checked: `max_train_label_end < cutoff` in every fold. |
| Cross-sectional preprocessing | Complete | Ranks are taken per date, so no statistics flow across time. Ridge standardisation is fitted on training rows only. |
| Corporate-action timing in features | Prototype | Features use the total-return close. A dividend therefore affects returns only from its ex-date, as in reality. Announcement dates are not modelled, and none of the features use them. |

## 4. Models and evaluation

| Item | Status | Evidence |
|---|---|---|
| Walk-forward training with annual refits | Complete | `models/walkforward.py`. Fold metadata (rows, dates, parameters) is saved per model. |
| Determinism | Complete on this machine | XGBoost uses `hist` with one thread and a fixed seed. A clean full re-run reproduced the selection file, every prediction CSV, every backtest file and every evaluation file byte for byte. |
| Cross-platform determinism | Partly verified | Floats are rounded to 10 significant digits in JSON (`%.12g` in CSV) to absorb last-bit differences. On Ubuntu (GitHub Actions, first run on 21 December 2026), `verify-results` regenerated the evaluation and summary tables from the committed predictions byte-identically to the Windows outputs. Model training and backtests have not been re-run on Linux or macOS, because CI has no data. |
| Metrics (IC, accuracy, MAE/RMSE, Sharpe, drawdown, turnover) | Complete | `evaluation/metrics.py`, unit-tested against hand calculations. |
| Block bootstrap | Complete | Circular block, 6 months, 10,000 replicates, seed 2026. Tests check block wrap-around, seed reproducibility, that intervals contain the estimate and shrink with n, and that the paired difference of identical series is zero. |
| Statistical power | Prototype (a limit of the design) | The minimum detectable IC difference is about 0.14, far above typical real edges. The "no improvement" verdict therefore excludes a large edge only. |
| Hyperparameter search breadth | Prototype | 5 ridge and 8 XGBoost configurations, fixed in advance. Deliberately small; a wider search on 107 months would mainly fit noise. |

## 5. Backtester

| Item | Status | Evidence |
|---|---|---|
| Timing (signal at close, trade at next open) | Complete | Enforced by `lag=1` and a guard that rejects same-session execution. |
| Drift, turnover and costs | Complete | Hand-worked examples in `tests/test_backtest.py` agree to 1e-15. Costs scale linearly with bps. Holding-period returns compound to the final equity. |
| Execution realism | Prototype | Fills at the open at a flat cost. There is no auction model, market impact, capacity limit, borrow cost, tax or cash yield. |
| Benchmark | Complete | SPY buy-and-hold on the same total-return construction and dates. |

## 6. Engineering

| Item | Status | Evidence |
|---|---|---|
| Package layout, CLI, pinned dependencies | Complete | `pyproject.toml` with exact pins and `requirements-lock.txt` (pip freeze, Python 3.11.3, Windows). |
| Lint, format and type checks | Complete locally | `ruff check`, `ruff format --check` and `mypy src/signallab` pass. |
| Test suite | Complete locally | 116 tests collected; all pass. Tests marked `data` need the downloaded panel and are skipped without it, as in CI. |
| `verify-results` (including `--refit`) | Complete locally | Returns VERIFIED. `--refit` re-trains the primary experiment and matches the committed predictions. |
| GitHub Actions CI | Complete | The first run on Ubuntu with Python 3.11 passed: Ruff, format check, mypy, 113 tests passed and 3 skipped (the `data` tests need the panel), and `verify-results` VERIFIED with the backtest recomputation skipped for lack of data. The Windows-frozen lockfile installed cleanly on Linux. |
| Clean-environment install from the lockfile | Complete | Fresh virtual environment on Windows, and a clean Ubuntu runner in CI. |

## 7. Unresolved limitations

1. **Power.** Nine assets and 95 months cannot detect realistic edges. A broader universe is the main fix.
2. **Data licence and point-in-time quality.** Raw data is not committed and must be re-downloaded. A licensed point-in-time source would be needed for any real decision.
3. **Hindsight universe.** The ETFs were chosen knowing they survived to 2026.
4. **Simplified execution.** Flat costs at the open; no impact, capacity, borrowing or tax.
5. **Exploratory finding not tested.** Ridge at the 63-session horizon (IC +0.161 over 31 quarters) came out of exploratory checks. It needs its own pre-registered test on data not used here before it means anything.
6. **Feature importance is in-sample.** Gain shares describe what the trees used during training, not what predicts out of sample.
7. **Cross-platform training reproducibility.** CI on Ubuntu reproduces the evaluation from committed predictions. Re-training on another OS has not been compared.
8. **No live or paper trading.** All figures are simulated backtests.
