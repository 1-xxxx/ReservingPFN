"""Phase 0 dataset assembly: load -> isolate -> filter -> split -> save.

Outputs are physically separated (AGENTS.md §1.2 rule 1)::

    data/processed/<vintage>/observed/<line>.npz   upper triangle, premium, token features
    data/processed/<vintage>/targets/<line>.npz    lower-triangle truth and reserve targets
    data/processed/companies.csv                   one row per (vintage, line, GRCODE)
    data/splits/company_split.csv                  frozen GRCODE -> validation / test

Estimators in later phases read ``observed/`` only. ``targets/`` is read by evaluation code.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.schedule_p import (
    FEATURE_NAMES,
    LINES,
    N_OBS,
    UPPER_MASK,
    VINTAGES,
    FilterConfig,
    ObservedTriangle,
    ReserveTargets,
    assign_company_split,
    build_records,
    exclusion_reason,
    extract_features_batch,
    load_raw,
    observe,
    reserve_targets,
    upper_empty_cells,
)


@dataclasses.dataclass(frozen=True)
class Phase0Config:
    raw_dir: Path
    processed_dir: Path
    split_file: Path
    vintages: tuple[str, ...]
    lines: tuple[str, ...]
    incurred_definition: str
    filters: FilterConfig
    validation_fraction: float
    split_seed: int

    @staticmethod
    def from_dict(d: dict, root: Path) -> "Phase0Config":
        data = d["data"]
        vintages = tuple(data["vintages"])
        for v in vintages:
            if v not in VINTAGES:
                raise KeyError(f"unknown vintage {v!r}")
        lines = tuple(data["lines"])
        if set(lines) != set(LINES):
            raise ValueError("Phase 0 contract: all six Schedule P lines must be included")
        split = d["split"]
        if split["scheme"] != "company_holdout":
            raise ValueError("Phase 0 decision (2026-12-15): split scheme is company_holdout (15% validation / 85% test)")
        return Phase0Config(
            raw_dir=root / data["raw_dir"],
            processed_dir=root / data["processed_dir"],
            split_file=root / split["file"],
            vintages=vintages,
            lines=lines,
            incurred_definition=data["incurred_definition"],
            filters=FilterConfig(**d["filters"]),
            validation_fraction=float(split["validation_fraction"]),
            split_seed=int(split["seed"]),
        )


@dataclasses.dataclass
class Phase0Dataset:
    companies: pd.DataFrame
    observed: dict[tuple[str, str], list[ObservedTriangle]]
    features: dict[tuple[str, str], np.ndarray]
    targets: dict[tuple[str, str], list[ReserveTargets]]
    split: dict[int, str]


def _observed_diagnostics(obs: ObservedTriangle) -> dict:
    """Per-company descriptors computed from the observed triangle only."""
    ep = obs.ep_net
    bad = np.flatnonzero((~np.isfinite(ep)) | (ep <= 0))
    first_ay = VINTAGES[obs.vintage]["first_ay"]
    absent = np.isnan(obs.paid_cum) & UPPER_MASK
    empty = upper_empty_cells(obs)
    return {
        "ep_net_total": float(np.nansum(ep)),
        "n_ay_ep_nonpositive_or_missing": int(len(bad)),
        "first_bad_ep_ay": int(first_ay + bad[0]) if len(bad) else 0,
        "upper_cells_absent": int(absent.sum()),
        "upper_cells_empty": int(empty.sum()),
        "upper_empty_rate": float(empty.sum()) / N_OBS,
    }


def build_phase0_dataset(cfg: Phase0Config) -> Phase0Dataset:
    rows = []
    observed: dict[tuple[str, str], list[ObservedTriangle]] = {}
    targets: dict[tuple[str, str], list[ReserveTargets]] = {}
    for vintage in cfg.vintages:
        for line in cfg.lines:
            records = build_records(load_raw(cfg.raw_dir, vintage, line))
            kept_obs, kept_tgt = [], []
            for rec in records:
                obs = observe(rec)
                reason = exclusion_reason(obs, cfg.filters)
                rows.append(
                    {
                        "vintage": vintage,
                        "line": line,
                        "grcode": rec.grcode,
                        "grname": rec.grname,
                        "single": rec.single,
                        "posted_reserve": rec.posted_reserve,
                        **_observed_diagnostics(obs),
                        "status": "excluded" if reason else "retained",
                        "exclusion_rule": reason or "",
                    }
                )
                if reason is None:
                    kept_obs.append(obs)
                    kept_tgt.append(reserve_targets(rec))
            observed[(vintage, line)] = kept_obs
            targets[(vintage, line)] = kept_tgt

    companies = pd.DataFrame(rows)
    strata = {k: [o.grcode for o in v] for k, v in observed.items()}
    split = assign_company_split(strata, cfg.validation_fraction, cfg.split_seed, cfg.vintages)
    companies["split"] = [
        split[g] if s == "retained" else "" for g, s in zip(companies["grcode"], companies["status"])
    ]
    features = {k: extract_features_batch(v, cfg.incurred_definition) for k, v in observed.items()}
    for k, f in features.items():
        if not np.isfinite(f).all():
            raise ValueError(f"{k}: non-finite token features among retained companies")
    return Phase0Dataset(companies=companies, observed=observed, features=features, targets=targets, split=split)


def split_table(split: dict[int, str]) -> pd.DataFrame:
    return pd.DataFrame(sorted(split.items()), columns=["grcode", "split"])


def save_processed(ds: Phase0Dataset, cfg: Phase0Config) -> list[Path]:
    written: list[Path] = []
    for (vintage, line), obs_list in ds.observed.items():
        obs_dir = cfg.processed_dir / vintage / "observed"
        tgt_dir = cfg.processed_dir / vintage / "targets"
        obs_dir.mkdir(parents=True, exist_ok=True)
        tgt_dir.mkdir(parents=True, exist_ok=True)
        grcodes = np.array([o.grcode for o in obs_list], dtype=np.int64)
        np.savez_compressed(
            obs_dir / f"{line}.npz",
            grcode=grcodes,
            split=np.array([ds.split[g] for g in grcodes.tolist()], dtype="U10"),
            ep_net=np.stack([o.ep_net for o in obs_list]) if obs_list else np.zeros((0, 10)),
            paid_cum=np.stack([o.paid_cum for o in obs_list]) if obs_list else np.zeros((0, 10, 10)),
            incurred_total=np.stack([o.incurred_total for o in obs_list]) if obs_list else np.zeros((0, 10, 10)),
            bulk=np.stack([o.bulk for o in obs_list]) if obs_list else np.zeros((0, 10, 10)),
            features=ds.features[(vintage, line)],
            feature_names=np.array(FEATURE_NAMES),
            incurred_definition=np.array(cfg.incurred_definition),
        )
        tg = ds.targets[(vintage, line)]
        np.savez_compressed(
            tgt_dir / f"{line}.npz",
            grcode=np.array([t.grcode for t in tg], dtype=np.int64),
            reserve=np.stack([t.reserve for t in tg]),
            reserve_lr=np.stack([t.reserve_lr for t in tg]),
            reserve_total=np.array([t.reserve_total for t in tg]),
            reserve_total_lr=np.array([t.reserve_total_lr for t in tg]),
            paid_latest=np.stack([t.paid_latest for t in tg]),
            paid_ultimate=np.stack([t.paid_ultimate for t in tg]),
            paid_cum_lower=np.stack([t.paid_cum_lower for t in tg]),
            incurred_total_lower=np.stack([t.incurred_total_lower for t in tg]),
            bulk_lower=np.stack([t.bulk_lower for t in tg]),
        )
        written += [obs_dir / f"{line}.npz", tgt_dir / f"{line}.npz"]
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    ds.companies.to_csv(cfg.processed_dir / "companies.csv", index=False)
    written.append(cfg.processed_dir / "companies.csv")
    return written


def load_observed(processed_dir: Path, vintage: str, line: str) -> dict[str, np.ndarray]:
    """Inputs for an estimator. Never returns lower-triangle values."""
    with np.load(Path(processed_dir) / vintage / "observed" / f"{line}.npz") as z:
        out = {k: z[k] for k in z.files}
    for name in ("paid_cum", "incurred_total", "bulk"):
        if out[name].size and not np.isnan(out[name][:, ~UPPER_MASK]).all():
            raise ValueError(f"observed file {vintage}/{line} carries lower-triangle values in {name}")
    return out


def load_targets(processed_dir: Path, vintage: str, line: str) -> dict[str, np.ndarray]:
    """Evaluation truth. Only evaluation code may call this."""
    with np.load(Path(processed_dir) / vintage / "targets" / f"{line}.npz") as z:
        return {k: z[k] for k in z.files}


def observed_triangles(processed_dir: Path, vintage: str, line: str) -> tuple[list[ObservedTriangle], np.ndarray]:
    """Rebuild ObservedTriangle objects (and their split labels) from the frozen observed/ file."""
    z = load_observed(processed_dir, vintage, line)
    out = [
        ObservedTriangle(vintage, line, int(g), z["ep_net"][k], z["paid_cum"][k], z["incurred_total"][k], z["bulk"][k])
        for k, g in enumerate(z["grcode"])
    ]
    return out, z["split"]
