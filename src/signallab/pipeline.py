"""Orchestration: validation-stage selection, locked test-stage walk-forward, backtests and evaluation.

Directory layout written under ``results_dir``:
  validation/   grid results and selection (selection itself -> configs/selected_hyperparameters.toml)
  test/<experiment>/predictions/<model>.csv, folds.json, importance_<model>.csv
  backtests/<variant>/<strategy>_daily.csv, <strategy>_periods.csv, summary.json
  evaluation/   signal metrics, bootstrap comparisons, decision
"""

from __future__ import annotations

import json
import platform
import subprocess
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import __version__
from .backtesting.engine import BacktestResult, run_backtest
from .backtesting.portfolio import buy_and_hold, equal_weights, long_short_weights, top_k_weights
from .config import PROJECT_ROOT, ResearchConfig, config_digest, file_sha256
from .data.process import Panel
from .evaluation.bootstrap import bootstrap_mean, paired_difference
from .evaluation.metrics import ic_by_year, per_date_signal, performance, summarise_signal
from .features.build import Labels, build_features, build_labels, model_inputs
from .models.estimators import BASELINES, RidgeModel, ScoreModel, complexity_key, make_baseline, make_xgb, xgb_grid
from .models.walkforward import Fold, evaluation_signals, make_folds, schedule, walk_forward

ML_MODELS = ("ridge", "xgboost")
ALL_MODELS = (*BASELINES, *ML_MODELS)
PROTOCOL_VALIDATION_LAST_SIGNAL = "2018-10-31"  # protocol section 8 (label must end before the test period)


class StageLockError(RuntimeError):
    """Raised when the test stage is requested before the validation selection is frozen."""


def _round_floats(obj: Any, sig: int = 10) -> Any:
    """Round floats to ``sig`` significant digits so saved JSON is stable across platforms/CPUs (last-bit noise)."""
    if isinstance(obj, float | np.floating):
        f = float(obj)
        return f if not np.isfinite(f) or f == 0 else float(f"{f:.{sig}g}")
    if isinstance(obj, dict):
        return {k: _round_floats(v, sig) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_round_floats(v, sig) for v in obj]
    return obj


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = _round_floats(obj)
    path.write_text(
        json.dumps(obj, indent=1, sort_keys=False, default=_json_default) + "\n", encoding="utf-8", newline="\n"
    )


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, pd.Timestamp):
        return o.strftime("%Y-%m-%d")
    raise TypeError(type(o))


def write_csv(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    if index and isinstance(out.index, pd.DatetimeIndex):
        out.index = out.index.strftime("%Y-%m-%d")
    out.to_csv(path, index=index, lineterminator="\n", float_format="%.12g")


def git_state() -> dict[str, Any]:
    def run(*a: str) -> str:
        try:
            return subprocess.run(
                ["git", *a], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def run_info(cfg: ResearchConfig, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    import sklearn
    import xgboost

    return {
        "signallab": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "research_config_sha256": cfg.digest,
        "git": git_state(),
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **(extra or {}),
    }


@dataclass
class Study:
    cfg: ResearchConfig
    panel: Panel
    _cache: dict[int, tuple[pd.DataFrame, Labels]] = field(default_factory=dict)
    _features: pd.DataFrame | None = None

    @property
    def calendar(self) -> pd.DatetimeIndex:
        return self.panel.calendar

    def ts(self, key: str, section: str = "split") -> pd.Timestamp:
        return pd.Timestamp(self.cfg.raw[section][key])

    @property
    def features(self) -> pd.DataFrame:
        if self._features is None:
            self._features = build_features(self.panel, self.cfg.assets, self.cfg.market)
        return self._features

    def inputs(self, horizon: int) -> tuple[pd.DataFrame, Labels]:
        if horizon not in self._cache:
            self._cache[horizon] = (model_inputs(self.features), build_labels(self.panel, self.cfg.assets, horizon))
        return self._cache[horizon]

    def pos(self, d: pd.Timestamp) -> int:
        p = self.calendar.get_loc(d)
        assert isinstance(p, int)
        return p

    # ----- signal dates -------------------------------------------------------------------------------------
    def validation_signals(self, horizon: int, freq: str = "monthly") -> pd.DatetimeIndex:
        cal = self.calendar
        first_exec = cal[self.pos(self.ts("validation_first_signal")) + 1]
        test_start = self.pos(self.ts("test_start_session"))
        sig = evaluation_signals(cal, schedule(cal, freq), first_exec, None, horizon)
        keep = pd.DatetimeIndex([d for d in sig if self.pos(d) + 1 + horizon < test_start])
        if not self.panel.synthetic and freq == "monthly" and horizon == self.cfg.horizon:
            span = (f"{keep[0]:%Y-%m-%d}", f"{keep[-1]:%Y-%m-%d}")
            if span != (self.cfg.raw["split"]["validation_first_signal"], PROTOCOL_VALIDATION_LAST_SIGNAL):
                raise AssertionError(f"validation signals {span} differ from protocol section 8")
        return keep

    def test_signals(self, horizon: int, freq: str) -> pd.DatetimeIndex:
        cal = self.calendar
        return evaluation_signals(cal, schedule(cal, freq), self.ts("test_start_session"), None, horizon)

    def backtest_end(self, signals: pd.DatetimeIndex, freq: str, lag: int = 1) -> pd.Timestamp:
        """Execution session of the scheduled signal that follows the last evaluated signal."""
        sched = schedule(self.calendar, freq)
        nxt = sched[sched > signals[-1]][0]
        return self.calendar[self.pos(nxt) + lag]


# ----- model factories ------------------------------------------------------------------------------------------
def factory_for(
    cfg: ResearchConfig,
    model: str,
    selection: dict[str, Any] | None,
    seed: int | None = None,
    hp: dict[str, Any] | None = None,
) -> Callable[[], ScoreModel]:
    if model in BASELINES:
        return lambda: make_baseline(model)
    params = hp if hp is not None else (selection or {})[model]
    if model == "ridge":
        return lambda: RidgeModel(alpha=float(params["alpha"]))
    if model == "xgboost":
        xcfg = cfg.raw["models"]["xgboost"]
        return lambda: make_xgb(xcfg, params, seed)
    raise KeyError(model)


def run_models(
    study: Study,
    folds: list[Fold],
    horizon: int,
    models: dict[str, Callable[[], ScoreModel]],
    window: int | None = None,
) -> dict[str, Any]:
    x, labels = study.inputs(horizon)
    first = study.ts("first_sample_date", "data")
    return {
        name: walk_forward(x, labels, study.calendar, folds, fac, study.cfg.embargo, first, window)
        for name, fac in models.items()
    }


# ----- validation stage -------------------------------------------------------------------------------------
def run_selection(study: Study, results_dir: Path, selection_file: Path) -> dict[str, Any]:
    cfg = study.cfg
    h = cfg.horizon
    sig = study.validation_signals(h)
    folds = make_folds(study.calendar, sig)
    test_start = study.ts("test_start_session")
    rows = []
    candidates: list[tuple[str, dict[str, Any]]] = [
        ("ridge", {"alpha": a}) for a in cfg.raw["models"]["ridge"]["grid_alpha"]
    ]
    candidates += [("xgboost", hp) for hp in xgb_grid(cfg.raw["models"]["xgboost"])]
    candidates += [(b, {}) for b in BASELINES if b != "equal_weight"]
    for name, hp in candidates:
        res = run_models(study, folds, h, {name: factory_for(cfg, name, None, hp=hp)})[name]
        for m in res.folds:
            if pd.Timestamp(m["max_train_label_end"]) >= test_start:
                raise AssertionError("validation training touched the test period")
        pdates = per_date_signal(res.predictions, cfg.top_k)
        s = summarise_signal(pdates, regression=False)
        rows.append(
            {
                "model": name,
                **{f"hp_{k}": v for k, v in hp.items()},
                "mean_ic": s["mean_ic"],
                "sd_ic": s["sd_ic"],
                "n_dates": s["n_ic"],
                "share_positive_ic": s["share_positive_ic"],
                "mean_top_minus_bottom": s["mean_top_minus_bottom"],
                "_hp": hp,
            }
        )
    table = pd.DataFrame(rows)
    chosen: dict[str, Any] = {}
    for name in ML_MODELS:
        sub = table[table["model"] == name]
        best = sub["mean_ic"].max()
        tied = sub[sub["mean_ic"] >= best - 0.001]
        hps: list[dict[str, Any]] = list(tied["_hp"])
        pick = min(hps, key=partial(complexity_key, name))
        chosen[name] = {
            **pick,
            "validation_mean_ic": float(sub.loc[sub["_hp"].apply(lambda v, p=pick: v == p), "mean_ic"].iloc[0]),
        }
    vdir = results_dir / "validation"
    write_csv(table.drop(columns="_hp"), vdir / "grid.csv")
    meta = {
        "validation_signals": {"first": sig[0], "last": sig[-1], "n": len(sig)},
        "folds": [{"year": f.year, "cutoff": f.cutoff, "n_dates": len(f.predict_dates)} for f in folds],
        "selected": chosen,
        "rule": "max mean Spearman IC; ties within 0.001 -> lower complexity",
        **run_info(cfg),
    }
    write_json(vdir / "selection.json", meta)
    lines = [
        "# Hyperparameters frozen by the validation stage (protocol section 9).",
        "# Written by `signallab train --stage validation`. Commit this file BEFORE `train --stage test`.",
        f'research_config_sha256 = "{cfg.digest}"',
        f'validation_first_signal = "{sig[0]:%Y-%m-%d}"',
        f'validation_last_signal = "{sig[-1]:%Y-%m-%d}"',
        "",
    ]
    for name, hp in chosen.items():
        lines.append(f"[{name}]")
        for k, v in hp.items():
            lines.append(f"{k} = {v!r}" if not isinstance(v, str) else f'{k} = "{v}"')
        lines.append("")
    selection_file.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return meta


def load_selection(cfg: ResearchConfig, selection_file: Path, require_committed: bool) -> dict[str, Any]:
    if not selection_file.exists():
        raise StageLockError(f"{selection_file} missing: run `train --stage validation` and commit it first")
    with open(selection_file, "rb") as f:
        sel = tomllib.load(f)
    if sel.get("research_config_sha256") != cfg.digest:
        raise StageLockError("selection was made under a different research configuration")
    if require_committed:
        rel = selection_file.resolve().relative_to(PROJECT_ROOT)
        tracked = (
            subprocess.run(
                ["git", "ls-files", "--error-unmatch", str(rel)], cwd=PROJECT_ROOT, capture_output=True
            ).returncode
            == 0
        )
        clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(rel)], cwd=PROJECT_ROOT).returncode == 0
        if not (tracked and clean):
            raise StageLockError("selected_hyperparameters.toml must be committed (unchanged) before the test stage")
    return sel


# ----- test stage --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Experiment:
    name: str
    horizon: int
    freq: str
    models: tuple[str, ...]
    window: int | None = None
    seed: int | None = None
    description: str = ""


def experiments(cfg: ResearchConfig) -> list[Experiment]:
    rb = cfg.raw["robustness"]
    h = cfg.horizon
    out = [Experiment("primary", h, "monthly", ALL_MODELS, description="pre-registered primary analysis")]
    out += [
        Experiment(f"xgb_seed_{s}", h, "monthly", ("xgboost",), seed=int(s), description="training-seed check")
        for s in rb["xgboost_extra_seeds"]
    ]
    out.append(
        Experiment(
            "rolling_5y",
            h,
            "monthly",
            ML_MODELS,
            window=int(rb["rolling_window_sessions"]),
            description="rolling 5-year training window",
        )
    )
    freq_for = {5: "weekly", 63: "quarterly"}
    out += [
        Experiment(
            f"horizon_{hz}",
            int(hz),
            freq_for[int(hz)],
            ALL_MODELS,
            description=f"h={hz} with {freq_for[int(hz)]} rebalancing, hyperparameters not re-tuned",
        )
        for hz in rb["horizons"]
    ]
    return out


def run_test_stage(
    study: Study, results_dir: Path, selection: dict[str, Any], only: list[str] | None = None
) -> dict[str, Any]:
    cfg = study.cfg
    done = {}
    for ex in experiments(cfg):
        if only and ex.name not in only:
            continue
        sig = study.test_signals(ex.horizon, ex.freq)
        if ex.name == "primary":
            exp_first, exp_last = cfg.raw["split"]["test_first_signal"], cfg.raw["split"]["test_last_signal"]
            if not study.panel.synthetic and (f"{sig[0]:%Y-%m-%d}", f"{sig[-1]:%Y-%m-%d}") != (exp_first, exp_last):
                raise AssertionError(f"primary test signals {sig[0]:%Y-%m-%d}..{sig[-1]:%Y-%m-%d} differ from protocol")
        folds = make_folds(study.calendar, sig)
        facs = {m: factory_for(cfg, m, selection, seed=ex.seed) for m in ex.models}
        res = run_models(study, folds, ex.horizon, facs, ex.window)
        edir = results_dir / "test" / ex.name
        fold_meta = {}
        for m, r in res.items():
            write_csv(r.predictions, edir / "predictions" / f"{m}.csv")
            if not r.importance.empty:
                write_csv(r.importance.rename_axis("fold").reset_index(), edir / f"importance_{m}.csv")
            fold_meta[m] = r.folds
        write_json(
            edir / "experiment.json",
            {
                "name": ex.name,
                "description": ex.description,
                "horizon": ex.horizon,
                "rebalance": ex.freq,
                "window_sessions": ex.window,
                "seed": ex.seed,
                "models": list(ex.models),
                "n_signals": len(sig),
                "first_signal": sig[0],
                "last_signal": sig[-1],
                "selection": {k: v for k, v in selection.items() if k in ML_MODELS},
                "folds": fold_meta,
                **run_info(cfg),
            },
        )
        done[ex.name] = len(sig)
    return done


# ----- backtests ---------------------------------------------------------------------------------------------
def read_predictions(results_dir: Path, experiment: str, model: str) -> pd.DataFrame:
    p = pd.read_csv(results_dir / "test" / experiment / "predictions" / f"{model}.csv", dtype={"ticker": str})
    p["date"] = pd.to_datetime(p["date"])
    return p


@dataclass(frozen=True)
class BacktestSpec:
    variant: str
    experiment: str
    freq: str
    cost_bps: float
    kind: str = "top_k"  # top_k | long_short
    k: int = 3
    price: str = "tr_open"
    quarterly_subset: bool = False


def backtest_specs(cfg: ResearchConfig) -> list[BacktestSpec]:
    c = cfg.one_way_bps
    rb = cfg.raw["robustness"]
    out = [BacktestSpec("primary", "primary", "monthly", c)]
    out += [BacktestSpec(f"cost_{b:g}bps", "primary", "monthly", float(b)) for b in rb["cost_bps"]]
    out.append(BacktestSpec("quarterly_rebalance", "primary", "quarterly", c, quarterly_subset=True))
    out += [BacktestSpec(f"top_{k}", "primary", "monthly", c, k=int(k)) for k in rb["top_k"]]
    out.append(BacktestSpec("long_short", "primary", "monthly", c, kind="long_short"))
    out.append(BacktestSpec("next_close_execution", "primary", "monthly", c, price="tr_close"))
    for ex in experiments(cfg)[1:]:
        out.append(BacktestSpec(ex.name, ex.name, ex.freq, c))
    return out


def run_backtests(study: Study, results_dir: Path) -> dict[str, Any]:
    cfg = study.cfg
    assets = cfg.assets
    summary: dict[str, Any] = {}
    exps = {e.name: e for e in experiments(cfg)}
    for spec in backtest_specs(cfg):
        ex = exps[spec.experiment]
        sig = study.test_signals(ex.horizon, ex.freq if not spec.quarterly_subset else "monthly")
        if spec.quarterly_subset:
            q = schedule(study.calendar, "quarterly")
            sig = sig[sig.isin(q)]
            # keep only quarters whose holding period (to the next quarter-end execution) ends inside the data
            while study.pos(q[q > sig[-1]][0]) + 1 >= len(study.calendar):
                sig = sig[:-1]
        end = study.backtest_end(sig, spec.freq)
        prices = study.panel[spec.price][assets]
        bdir = results_dir / "backtests" / spec.variant
        res: dict[str, BacktestResult] = {}
        ew = equal_weights(sig, assets)
        res["equal_weight"] = run_backtest(prices, ew, spec.cost_bps, end=end)
        for m in ex.models:
            pred = read_predictions(results_dir, spec.experiment, m)
            pred = pred[pred["date"].isin(sig)]
            if pred["date"].nunique() != len(sig):
                raise AssertionError(f"{spec.variant}/{m}: predictions do not cover every signal date")
            if m == "equal_weight":
                continue
            if spec.kind == "long_short":
                w = long_short_weights(pred, assets, spec.k)
                res[m] = run_backtest(prices, w, spec.cost_bps, end=end, long_only=False)
            else:
                w = top_k_weights(pred, assets, spec.k)
                res[m] = run_backtest(prices, w, spec.cost_bps, end=end)
        if spec.variant == "primary" or spec.variant.startswith("cost_"):
            spy = study.panel[spec.price][[cfg.market]]
            res["spy_buy_hold"] = run_backtest(
                spy, buy_and_hold(sig[0], [cfg.market], cfg.market), spec.cost_bps, end=end
            )
        bench = res["equal_weight"].daily["net_ret"]
        vs: dict[str, Any] = {}
        for name, r in res.items():
            write_csv(r.daily.reset_index(), bdir / f"{name}_daily.csv")
            write_csv(r.periods, bdir / f"{name}_periods.csv")
            vs[name] = performance(r.daily, None if name == "equal_weight" else bench)
        write_json(
            bdir / "summary.json",
            {
                "spec": spec.__dict__,
                "first_signal": sig[0],
                "last_signal": sig[-1],
                "n_signals": len(sig),
                "end": end,
                "strategies": vs,
            },
        )
        summary[spec.variant] = vs
    return summary


# ----- evaluation ---------------------------------------------------------------------------------------------
def classify(d_ic: dict[str, Any], d_ret: dict[str, Any]) -> str:
    if d_ic["estimate"] <= 0 or d_ret["estimate"] <= 0:
        return "no improvement"
    if d_ic["ci_low"] > 0 and d_ret["ci_low"] > 0:
        return "ML improved over the baseline"
    return "inconclusive"


def read_periods(results_dir: Path, variant: str, strategy: str) -> pd.DataFrame:
    p = pd.read_csv(results_dir / "backtests" / variant / f"{strategy}_periods.csv")
    p["exec_date"] = pd.to_datetime(p["exec_date"])
    return p


def evaluate(cfg: ResearchConfig, results_dir: Path) -> dict[str, Any]:
    bs = cfg.raw["bootstrap"]
    block, reps, seed, conf = (
        int(bs["block_length_months"]),
        int(bs["replicates"]),
        int(bs["seed"]),
        float(bs["confidence"]),
    )
    edir = results_dir / "evaluation"
    signal: dict[str, Any] = {}
    per_dates: dict[tuple[str, str], pd.DataFrame] = {}
    for ex in experiments(cfg):
        signal[ex.name] = {}
        for m in ex.models:
            pd_ = per_date_signal(read_predictions(results_dir, ex.name, m), cfg.top_k)
            per_dates[(ex.name, m)] = pd_
            write_csv(pd_, edir / "per_date" / ex.name / f"{m}.csv")
            s = summarise_signal(pd_, regression=m in ML_MODELS)
            if m != "equal_weight":
                s["mean_ic_bootstrap"] = bootstrap_mean(pd_["ic"].to_numpy(), block, reps, seed, conf)
                s["ic_by_year"] = {int(y): float(v) for y, v in ic_by_year(pd_)["mean_ic"].items()}
            signal[ex.name][m] = s
    write_json(edir / "signal_metrics.json", signal)

    base = cfg.raw["interpretation"]["primary_baseline"]
    comps: dict[str, Any] = {}
    for m in ML_MODELS:
        a, b = per_dates[("primary", m)], per_dates[("primary", base)]
        if not (a["date"].to_numpy() == b["date"].to_numpy()).all():
            raise AssertionError("IC series misaligned")
        d_ic = paired_difference(a["ic"].to_numpy(), b["ic"].to_numpy(), block, reps, seed, conf)
        pa, pb = read_periods(results_dir, "primary", m), read_periods(results_dir, "primary", base)
        if not (pa["exec_date"].to_numpy() == pb["exec_date"].to_numpy()).all():
            raise AssertionError("period returns misaligned")
        d_ret = paired_difference(pa["net_ret"].to_numpy(), pb["net_ret"].to_numpy(), block, reps, seed, conf)
        comps[f"{m}_vs_{base}"] = {
            "ic_difference": d_ic,
            "monthly_net_return_difference": d_ret,
            "outcome": classify(d_ic, d_ret),
        }
    ew = read_periods(results_dir, "primary", "equal_weight")
    vs_ew = {}
    for m in ALL_MODELS:
        if m == "equal_weight":
            continue
        pm = read_periods(results_dir, "primary", m)
        vs_ew[m] = paired_difference(pm["net_ret"].to_numpy(), ew["net_ret"].to_numpy(), block, reps, seed, conf)
    # Predeclared subperiods (descriptive): split by execution date.
    split = pd.Timestamp(cfg.raw["robustness"]["subperiod_split"])
    sub: dict[str, Any] = {}
    for label, sel in (("2019-2022", lambda d: d < split), ("2023-2026", lambda d: d >= split)):
        sub[label] = {}
        for m in ALL_MODELS:
            per_all = read_periods(results_dir, "primary", m)
            pdm = per_dates[("primary", m)]
            if len(per_all) != len(pdm):
                raise AssertionError("one holding period per signal date expected")
            mask = sel(per_all["exec_date"]).to_numpy()  # k-th period is executed from the k-th signal
            per = per_all[mask]
            months = len(per)
            growth = float(np.prod(1 + per["net_ret"].to_numpy()))
            sub[label][m] = {
                "months": months,
                "ann_return_net": growth ** (12 / months) - 1,
                "mean_ic": float(pdm.loc[mask, "ic"].mean()) if m != "equal_weight" else None,
            }
    decision = {
        "primary_model": cfg.raw["interpretation"]["primary_model"],
        "primary_baseline": base,
        "cost_bps": cfg.one_way_bps,
        "comparisons": comps,
        "vs_equal_weight_monthly_net": vs_ew,
        "subperiods": sub,
        "bootstrap": bs,
        "rule": "improved iff dIC>0 and dRet>0 with both 95% CI lower bounds >0; inconclusive if both "
        "point estimates >0 but a CI includes 0; otherwise no improvement",
    }
    write_json(edir / "decision.json", decision)
    return decision


def manifest(results_dir: Path) -> dict[str, str]:
    files = sorted(p for p in results_dir.rglob("*") if p.is_file() and p.name != "manifest.json")
    m = {p.relative_to(results_dir).as_posix(): file_sha256(p) for p in files}
    write_json(results_dir / "manifest.json", {"files": m, "digest": config_digest(m)})
    return m
