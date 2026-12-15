from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.data import schedule_p as sp
from src.data.pipeline import Phase0Config, build_phase0_dataset

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "phase0_data.yaml"


def load_config_dict() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def phase0_cfg() -> Phase0Config:
    cfg = Phase0Config.from_dict(load_config_dict(), ROOT)
    for v in cfg.vintages:
        for line in cfg.lines:
            assert sp.raw_file(cfg.raw_dir, v, line).exists(), (
                "raw CAS data missing: run `uv run python scripts/download_schedule_p.py`"
            )
    return cfg


@pytest.fixture(scope="session")
def phase0_dataset(phase0_cfg):
    return build_phase0_dataset(phase0_cfg)


def random_record(rng: np.random.Generator, grcode: int = 1, line: str = "ppauto") -> sp.CompanyRecord:
    """Synthetic full triangle with long tails, negative increments, zeros and IBNR."""
    ep = rng.uniform(50.0, 5000.0, size=10).round()
    ult_lr = rng.uniform(0.3, 1.2, size=10)
    pattern = np.cumsum(rng.dirichlet(np.full(10, 0.8)))
    paid = ep[:, None] * ult_lr[:, None] * pattern[None, :]
    paid += rng.normal(0.0, 0.03, size=(10, 10)) * ep[:, None]  # creates negative increments
    paid = np.maximum.accumulate(paid, axis=1) * rng.choice([1.0, 0.98], size=(10, 10))
    case = np.abs(rng.normal(0.0, 0.2, size=(10, 10))) * ep[:, None] * (1 - pattern)[None, :]
    bulk = np.abs(rng.normal(0.0, 0.1, size=(10, 10))) * ep[:, None] * (1 - pattern)[None, :]
    incurred = paid + case + bulk
    zero = rng.random((10, 10)) < 0.05
    paid, incurred, bulk = (np.where(zero, 0.0, a).round() for a in (paid, incurred, bulk))
    return sp.CompanyRecord(
        vintage="cas_1988_1997", line=line, grcode=grcode, grname=f"synthetic {grcode}", single=1,
        posted_reserve=float(rng.uniform(0, 1e4)), ep_net=ep, paid_cum=paid, incurred_total=incurred, bulk=bulk,
    )


def with_lower(record: sp.CompanyRecord, value: float | np.ndarray) -> sp.CompanyRecord:
    """Copy of ``record`` with every lower-triangle loss cell replaced by ``value``."""
    import dataclasses

    def put(a):
        out = np.array(a, copy=True)
        out[sp.LOWER_MASK] = value if np.isscalar(value) else np.asarray(value)[sp.LOWER_MASK]
        return out

    return dataclasses.replace(
        record, paid_cum=put(record.paid_cum), incurred_total=put(record.incurred_total), bulk=put(record.bulk)
    )
