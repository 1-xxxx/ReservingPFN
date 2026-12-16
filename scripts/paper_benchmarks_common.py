"""Shared helpers of the post hoc benchmark comparisons A1-A3 (docs/paper_benchmarks_plan.md).

Every run script selects triangles with :func:`select`, saves predictions with :func:`save_once` before it reads any
target, and scores draws with :func:`score` (the per-triangle metrics of src/eval/metrics.py plus the R9 pinball
losses, on the r_total scale = amounts / sum of the 10 EP).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_phase4_test import TAUS, load_all, targets  # noqa: E402
from src.data.pipeline import Phase0Config  # noqa: E402
from src.eval.metrics import company_metrics  # noqa: E402

OUT = ROOT / "reports/paper_benchmarks"
CONFIG = ROOT / "configs/paper_benchmarks.yaml"
KEY = ["vintage", "line", "grcode"]


def load() -> tuple[list, pd.DataFrame]:
    """All 885 triangles (observed upper triangles only) and their metadata, in the Phase 4 order."""
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    return load_all(p0.processed_dir)


def processed_dir() -> Path:
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    return p0.processed_dir


def select(obs: list, meta: pd.DataFrame, validation_only: bool) -> tuple[list, pd.DataFrame]:
    """R2: debug, smoke and development runs use validation companies only (asserted)."""
    if not validation_only:
        return obs, meta
    keep = (meta.split == "validation").to_numpy()
    o = [x for x, k in zip(obs, keep) if k]
    m = meta[keep].reset_index(drop=True)
    assert_validation(m)
    return o, m


def assert_validation(meta: pd.DataFrame) -> None:
    if len(meta) == 0 or set(meta.split) != {"validation"}:
        raise AssertionError("rule R2: a development run may use validation companies only")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_once(path: Path, meta_info: dict, **arrays) -> dict:
    """Write an .npz of predictions and a .json with its SHA-256; refuse to overwrite (one test run per method)."""
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} exists: each method is run on the test fold once. Use --rescore.")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    info = {**meta_info, "predictions": path.name, "predictions_sha256": sha256(path)}
    path.with_suffix(".json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    return info


def load_checked(path: Path) -> tuple[dict, dict]:
    path = Path(path)
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if sha256(path) != info["predictions_sha256"]:
        raise SystemExit(f"{path}: SHA-256 differs from {path.with_suffix('.json').name}")
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}, info


def read_targets(meta: pd.DataFrame) -> np.ndarray:
    """r_total of each row of meta. Call only after the predictions of the run are saved."""
    return targets(processed_dir(), meta.reset_index(drop=True))


def score(meta: pd.DataFrame, draws: list[np.ndarray], point: np.ndarray, y: np.ndarray, method: str,
          status: list[str] | None = None, note: list[str] | None = None) -> pd.DataFrame:
    """Per-triangle metrics from draws of r_total (a one-element array is a point mass)."""
    rows = []
    meta = meta.reset_index(drop=True)
    for k in range(len(meta)):
        x = np.asarray(draws[k], dtype=np.float64)
        m = company_metrics(float(point[k]), x, float(y[k]), 1.0)
        q = np.quantile(x, TAUS)
        for tau, qt in zip(TAUS, q):
            d = y[k] - qt
            m[f"pinball_{tau:g}"] = max(tau * d, (tau - 1) * d)
        m["true_reserve"] = float(y[k]) * float(meta.at[k, "ep_total"])
        m["n_draws"] = int(x.size)
        rows.append(m)
    df = pd.concat([meta, pd.DataFrame(rows)], axis=1).assign(method=method)
    if status is not None:
        df["status"] = status
    if note is not None:
        df["note"] = note
    return df


def read_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8")) if CONFIG.exists() else {}


def write_config_section(name: str, section: dict) -> None:
    cfg = read_config()
    cfg[name] = section
    CONFIG.write_text("# Post hoc benchmarks A1-A3: choices made on the validation fold only "
                      "(docs/paper_benchmarks_plan.md).\n" + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
