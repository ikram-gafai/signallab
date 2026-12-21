"""Load the frozen research configuration and provide hashing helpers."""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
RESEARCH_FILE = CONFIG_DIR / "research.toml"
SELECTION_FILE = CONFIG_DIR / "selected_hyperparameters.toml"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def config_digest(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("ascii")).hexdigest()


def load_toml(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        return tomllib.load(f)


@dataclass(frozen=True)
class ResearchConfig:
    raw: dict[str, Any]

    @property
    def assets(self) -> list[str]:
        return list(self.raw["universe"]["assets"])

    @property
    def market(self) -> str:
        return str(self.raw["universe"]["market"])

    @property
    def tickers(self) -> list[str]:
        return [*self.assets, self.market]

    @property
    def horizon(self) -> int:
        return int(self.raw["label"]["horizon_sessions"])

    @property
    def embargo(self) -> int:
        return int(self.raw["split"]["embargo_sessions"])

    @property
    def one_way_bps(self) -> float:
        return float(self.raw["costs"]["one_way_bps"])

    @property
    def top_k(self) -> int:
        return int(self.raw["execution"]["top_k"])

    def section(self, name: str) -> dict[str, Any]:
        return dict(self.raw[name])

    @property
    def digest(self) -> str:
        return config_digest(self.raw)


def load_research_config(path: Path = RESEARCH_FILE) -> ResearchConfig:
    return ResearchConfig(load_toml(path))
