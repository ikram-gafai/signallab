"""Score models: naive/constant and quantitative baselines, ridge regression, XGBoost.

Every model maps a design matrix (rows = (date, ticker)) to a score; higher = expected to outperform the
cross-section. Preprocessing statistics (ridge standardisation) are estimated in ``fit`` from training rows
only. Baselines ignore the training data entirely.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd


class ScoreModel(Protocol):
    name: str

    def fit(self, x: pd.DataFrame, y: pd.Series) -> ScoreModel: ...

    def predict(self, x: pd.DataFrame) -> np.ndarray: ...

    def importance(self) -> dict[str, float]: ...

    @property
    def params(self) -> dict[str, Any]: ...


@dataclass
class ConstantModel:
    """Naive baseline: no information, the same score for every asset (portfolio = equal weight)."""

    name: str = "equal_weight"

    def fit(self, x: pd.DataFrame, y: pd.Series) -> ConstantModel:
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(x))

    def importance(self) -> dict[str, float]:
        return {}

    @property
    def params(self) -> dict[str, Any]:
        return {}


@dataclass
class FeatureScoreModel:
    """Quantitative baseline: score = sign * one input column (no fitting).

    Inputs are per-date ranks of the raw feature, a monotone transform, so the induced ranking (and Spearman IC)
    is identical to ranking on the raw feature itself.
    """

    feature: str
    sign: float = 1.0
    name: str = "feature_score"

    def fit(self, x: pd.DataFrame, y: pd.Series) -> FeatureScoreModel:
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return self.sign * x[self.feature].to_numpy(dtype="float64")

    def importance(self) -> dict[str, float]:
        return {self.feature: 1.0}

    @property
    def params(self) -> dict[str, Any]:
        return {"feature": self.feature, "sign": self.sign}


@dataclass
class RidgeModel:
    alpha: float
    name: str = "ridge"
    _mean: np.ndarray | None = field(default=None, repr=False)
    _sd: np.ndarray | None = field(default=None, repr=False)
    _coef: np.ndarray | None = field(default=None, repr=False)
    _intercept: float = 0.0
    _cols: list[str] = field(default_factory=list, repr=False)

    def fit(self, x: pd.DataFrame, y: pd.Series) -> RidgeModel:
        from sklearn.linear_model import Ridge

        a = x.to_numpy(dtype="float64")
        self._cols = list(x.columns)
        self._mean = a.mean(axis=0)
        sd = a.std(axis=0, ddof=0)
        self._sd = np.where(sd > 0, sd, 1.0)
        z = (a - self._mean) / self._sd
        m = Ridge(alpha=self.alpha, fit_intercept=True).fit(z, y.to_numpy(dtype="float64"))
        self._coef = np.asarray(m.coef_, dtype="float64")
        self._intercept = float(m.intercept_)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        if self._coef is None or self._mean is None or self._sd is None:
            raise RuntimeError("RidgeModel.predict before fit")
        if list(x.columns) != self._cols:
            raise ValueError("prediction columns differ from training columns")
        z = (x.to_numpy(dtype="float64") - self._mean) / self._sd
        return np.asarray(z @ self._coef + self._intercept)

    def importance(self) -> dict[str, float]:
        """Standardised coefficients (sign kept)."""
        return {c: float(v) for c, v in zip(self._cols, self._coef if self._coef is not None else [], strict=False)}

    @property
    def params(self) -> dict[str, Any]:
        return {"alpha": self.alpha}


@dataclass
class XGBoostModel:
    max_depth: int
    n_estimators: int
    min_child_weight: float
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    seed: int = 2026
    nthread: int = 1
    tree_method: str = "hist"
    objective: str = "reg:squarederror"
    name: str = "xgboost"
    _booster: Any = field(default=None, repr=False)
    _cols: list[str] = field(default_factory=list, repr=False)

    def fit(self, x: pd.DataFrame, y: pd.Series) -> XGBoostModel:
        import xgboost as xgb

        self._cols = list(x.columns)
        d = xgb.DMatrix(x.to_numpy(dtype="float64"), label=y.to_numpy(dtype="float64"), feature_names=self._cols)
        p = {
            "objective": self.objective,
            "max_depth": self.max_depth,
            "eta": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "min_child_weight": self.min_child_weight,
            "tree_method": self.tree_method,
            "nthread": self.nthread,
            "seed": self.seed,
            "base_score": 0.0,
            "verbosity": 0,
        }
        self._booster = xgb.train(p, d, num_boost_round=self.n_estimators)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        import xgboost as xgb

        if self._booster is None:
            raise RuntimeError("XGBoostModel.predict before fit")
        if list(x.columns) != self._cols:
            raise ValueError("prediction columns differ from training columns")
        return np.asarray(self._booster.predict(xgb.DMatrix(x.to_numpy(dtype="float64"), feature_names=self._cols)))

    def importance(self) -> dict[str, float]:
        """Total gain per feature (in-sample, training fold). Not a causal or out-of-sample measure."""
        if self._booster is None:
            return {}
        g = self._booster.get_score(importance_type="total_gain")
        return {c: float(g.get(c, 0.0)) for c in self._cols}

    @property
    def params(self) -> dict[str, Any]:
        return {
            "max_depth": self.max_depth,
            "n_estimators": self.n_estimators,
            "min_child_weight": self.min_child_weight,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "seed": self.seed,
            "nthread": self.nthread,
            "tree_method": self.tree_method,
            "objective": self.objective,
        }


BASELINES = ("equal_weight", "momentum_12_1", "low_vol")


def make_baseline(name: str) -> ScoreModel:
    if name == "equal_weight":
        return ConstantModel()
    if name == "momentum_12_1":
        return FeatureScoreModel("mom_12_1", 1.0, name="momentum_12_1")
    if name == "low_vol":
        return FeatureScoreModel("vol_63", -1.0, name="low_vol")
    raise KeyError(name)


def xgb_grid(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"max_depth": d, "n_estimators": n, "min_child_weight": w}
        for d in cfg["grid_max_depth"]
        for n in cfg["grid_n_estimators"]
        for w in cfg["grid_min_child_weight"]
    ]


def make_xgb(cfg: dict[str, Any], hp: dict[str, Any], seed: int | None = None) -> XGBoostModel:
    return XGBoostModel(
        max_depth=int(hp["max_depth"]),
        n_estimators=int(hp["n_estimators"]),
        min_child_weight=float(hp["min_child_weight"]),
        learning_rate=float(cfg["learning_rate"]),
        subsample=float(cfg["subsample"]),
        colsample_bytree=float(cfg["colsample_bytree"]),
        seed=int(cfg["seed"] if seed is None else seed),
        nthread=int(cfg["nthread"]),
        tree_method=str(cfg["tree_method"]),
        objective=str(cfg["objective"]),
    )


def complexity_key(name: str, hp: dict[str, Any]) -> tuple[float, ...]:
    """Smaller = simpler. Used only to break validation ties (protocol section 9)."""
    if name == "xgboost":
        return (hp["max_depth"], hp["n_estimators"], -hp["min_child_weight"])
    if name == "ridge":
        return (-hp["alpha"],)
    return ()
