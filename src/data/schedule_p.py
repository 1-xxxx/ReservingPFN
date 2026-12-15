"""CAS / NAIC Schedule P loss reserving data: loading, triangle isolation, normalisation.

This module fixes the Phase 0 data contract (AGENTS.md §1.2 and §2). Conventions:

* Accident-year index ``i = 1..10`` and development lag ``j = 1..10`` are 1-indexed in
  documentation and in the token features; arrays are 0-indexed (row ``i-1``, column ``j-1``).
* Upper (observed) triangle: ``i + j <= 11`` (55 cells). Lower (truth) triangle:
  ``i + j > 11`` (45 cells).
* Amounts are in USD thousands, as in the CAS files. Losses are net of reinsurance and
  include defence and cost-containment expenses (Schedule P Parts 2-4).
* ``EP_i`` is the net earned premium of accident year ``i`` (Schedule P Part 1).

Leakage barrier
---------------
The only object that holds lower-triangle values is :class:`CompanyRecord`. Everything an
estimator may see is an :class:`ObservedTriangle`, created by :func:`observe`, whose lower
cells are NaN by construction and checked in ``__post_init__``. Feature extraction
(:func:`extract_features`) and the exclusion rules (:func:`exclusion_reason`) accept only
an ``ObservedTriangle``. Only :func:`reserve_targets` reads the lower triangle, and its
output is written to a separate ``targets/`` directory.

No statistic computed across cells, accident years or companies (mean, standard
deviation, maximum, quantile) is used for scaling. The only normalisation is the division
of row ``i`` by its own premium ``EP_i``, which is known at the valuation date.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Triangle geometry
# ---------------------------------------------------------------------------

N_AY = 10
N_LAG = 10
_I, _J = np.meshgrid(np.arange(1, N_AY + 1), np.arange(1, N_LAG + 1), indexing="ij")
UPPER_MASK = (_I + _J) <= N_AY + 1  # (10, 10) bool, True on the 55 observed cells
LOWER_MASK = ~UPPER_MASK
UPPER_MASK.setflags(write=False)
LOWER_MASK.setflags(write=False)
UPPER_INDEX = np.argwhere(UPPER_MASK)  # (55, 2), 0-indexed, ordered by i then j
N_OBS = int(UPPER_MASK.sum())
LATEST_LAG = N_AY - np.arange(N_AY)  # 1-indexed latest observed lag of AY i: 11 - i

FEATURE_NAMES = (
    "i_over_10",
    "j_over_10",
    "calendar_over_20",
    "paid_inc_lr",
    "paid_cum_lr",
    "incurred_inc_lr",
    "incurred_cum_lr",
    "case_reserve_lr",
)
N_FEATURES = len(FEATURE_NAMES)

# ---------------------------------------------------------------------------
# Source files
# ---------------------------------------------------------------------------

LINES = ("ppauto", "comauto", "wkcomp", "medmal", "othliab", "prodliab")
LINE_LABELS = {
    "ppauto": "Private Passenger Auto Liability/Medical (B)",
    "comauto": "Commercial Auto/Truck Liability/Medical (C)",
    "wkcomp": "Workers' Compensation (D)",
    "medmal": "Medical Malpractice - Claims Made (F2)",
    "othliab": "Other Liability - Occurrence (H1)",
    "prodliab": "Products Liability - Occurrence (R1)",
}
VINTAGES = {
    "cas_1988_1997": {"first_ay": 1988, "pattern": "{line}_pos.csv"},
    "cas_1998_2007": {"first_ay": 1998, "pattern": "{line}_pos_98-07.csv"},
}

_SUFFIX = re.compile(r"_(B|C|D|F2|H1|h1|R1)$")
_RENAME = {
    "GRCODE": "grcode",
    "GRNAME": "grname",
    "AccidentYear": "accident_year",
    "DevelopmentYear": "development_year",
    "DevelopmentLag": "lag",
    "IncurLoss": "incurred_total",  # 1988-1997 files
    "IncurredLosses": "incurred_total",  # 1998-2007 files
    "CumPaidLoss": "paid_cum",
    "BulkLoss": "bulk",
    "EarnedPremDIR": "ep_direct",
    "EarnedPremCeded": "ep_ceded",
    "EarnedPremNet": "ep_net",
    "Single": "single",
    "PostedReserve97": "posted_reserve",
    "PostedReserves2007": "posted_reserve",
}
LOSS_COLUMNS = ("incurred_total", "paid_cum", "bulk")
CANONICAL_COLUMNS = tuple(dict.fromkeys(_RENAME.values()))


def raw_file(raw_dir: Path | str, vintage: str, line: str) -> Path:
    if vintage not in VINTAGES:
        raise KeyError(f"unknown vintage {vintage!r}")
    if line not in LINES:
        raise KeyError(f"unknown line {line!r}")
    return Path(raw_dir) / vintage / VINTAGES[vintage]["pattern"].format(line=line)


def load_raw(raw_dir: Path | str, vintage: str, line: str) -> pd.DataFrame:
    """Read one CAS file and return it with canonical column names and checked keys."""
    path = raw_file(raw_dir, vintage, line)
    df = pd.read_csv(path)
    df = df.rename(columns={c: _SUFFIX.sub("", c) for c in df.columns})
    df = df.rename(columns=_RENAME)
    absent = [c for c in CANONICAL_COLUMNS if c not in df.columns]
    if absent:
        raise ValueError(f"{path.name}: missing columns {absent}")
    df = df[list(CANONICAL_COLUMNS)].copy()

    first_ay = VINTAGES[vintage]["first_ay"]
    df["i"] = df["accident_year"] - first_ay + 1
    df["j"] = df["lag"]
    if not df["i"].between(1, N_AY).all() or not df["j"].between(1, N_LAG).all():
        raise ValueError(f"{path.name}: accident year or lag outside the 10x10 grid")
    if not (df["development_year"] == df["accident_year"] + df["lag"] - 1).all():
        raise ValueError(f"{path.name}: DevelopmentYear != AccidentYear + DevelopmentLag - 1")
    if df.duplicated(["grcode", "i", "j"]).any():
        raise ValueError(f"{path.name}: duplicated (GRCODE, AccidentYear, DevelopmentLag) rows")
    df["vintage"] = vintage
    df["line"] = line
    return df


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


def _readonly(a: np.ndarray) -> np.ndarray:
    a = np.array(a, dtype=np.float64, copy=True)
    a.setflags(write=False)
    return a


@dataclasses.dataclass(frozen=True)
class CompanyRecord:
    """Full 10x10 data of one company in one line. Holds the lower triangle: never pass
    it to an estimator; use :func:`observe` and :func:`reserve_targets` instead."""

    vintage: str
    line: str
    grcode: int
    grname: str
    single: int
    posted_reserve: float
    ep_net: np.ndarray  # (10,), NaN when the accident year has no row
    paid_cum: np.ndarray  # (10, 10), NaN where the source row is absent
    incurred_total: np.ndarray  # (10, 10) Schedule P Part 2 (includes bulk + IBNR)
    bulk: np.ndarray  # (10, 10) Schedule P Part 4 (bulk + IBNR reserves)


@dataclasses.dataclass(frozen=True)
class ObservedTriangle:
    """What is known at the valuation date: premium and the upper triangle only."""

    vintage: str
    line: str
    grcode: int
    ep_net: np.ndarray  # (10,)
    paid_cum: np.ndarray  # (10, 10), NaN on the lower triangle
    incurred_total: np.ndarray  # (10, 10), NaN on the lower triangle
    bulk: np.ndarray  # (10, 10), NaN on the lower triangle

    def __post_init__(self) -> None:
        if np.shape(self.ep_net) != (N_AY,):
            raise ValueError("ep_net must have shape (10,)")
        for name in LOSS_COLUMNS:
            a = getattr(self, name)
            if np.shape(a) != (N_AY, N_LAG):
                raise ValueError(f"{name} must have shape (10, 10)")
            if not np.isnan(a[LOWER_MASK]).all():
                raise ValueError(f"{name}: lower-triangle cells must be NaN in an ObservedTriangle")
            object.__setattr__(self, name, _readonly(a))
        object.__setattr__(self, "ep_net", _readonly(self.ep_net))


@dataclasses.dataclass(frozen=True)
class ReserveTargets:
    """Lower-triangle truth. R_i = Paid_{i,10} - Paid_{i,11-i}; R_1 = 0 by definition."""

    vintage: str
    line: str
    grcode: int
    reserve: np.ndarray  # (10,) R_i in USD thousands
    reserve_lr: np.ndarray  # (10,) r_i = R_i / EP_i
    reserve_total: float  # sum_i R_i
    reserve_total_lr: float  # sum_i R_i / sum_{i=1..10} EP_i
    paid_latest: np.ndarray  # (10,) Paid_{i,11-i}
    paid_ultimate: np.ndarray  # (10,) Paid_{i,10}
    paid_cum_lower: np.ndarray  # (10, 10), NaN on the upper triangle
    incurred_total_lower: np.ndarray  # (10, 10), NaN on the upper triangle
    bulk_lower: np.ndarray  # (10, 10), NaN on the upper triangle


# ---------------------------------------------------------------------------
# Building records
# ---------------------------------------------------------------------------


def _grid(rows: pd.DataFrame, column: str) -> np.ndarray:
    out = np.full((N_AY, N_LAG), np.nan)
    out[rows["i"].to_numpy() - 1, rows["j"].to_numpy() - 1] = rows[column].to_numpy(dtype=np.float64)
    return out


def build_records(df: pd.DataFrame) -> list[CompanyRecord]:
    """Turn the canonical rows of one file into one :class:`CompanyRecord` per GRCODE.

    Accident-year attributes (EP_i, Single, posted reserve) are read from upper-triangle
    rows only, so a corrupted lower triangle cannot alter them. EP_i must be identical on
    every upper-triangle row of accident year i.
    """
    records = []
    for grcode, rows in df.groupby("grcode", sort=True):
        upper_rows = rows[rows["i"] + rows["j"] <= N_AY + 1]
        ep = np.full(N_AY, np.nan)
        for i, ay_rows in upper_rows.groupby("i"):
            values = ay_rows["ep_net"].to_numpy(dtype=np.float64)
            if not np.all(values == values[0]):
                raise ValueError(f"GRCODE {grcode}: EP_net varies across lags within AY index {i}")
            ep[i - 1] = values[0]
        has_upper = len(upper_rows) > 0
        meta_row = upper_rows.sort_values(["i", "j"]).iloc[0] if has_upper else rows.iloc[0]
        if has_upper and upper_rows["single"].nunique() > 1:
            raise ValueError(f"GRCODE {grcode}: Single flag not constant")
        records.append(
            CompanyRecord(
                vintage=str(meta_row["vintage"]),
                line=str(meta_row["line"]),
                grcode=int(grcode),
                grname=str(meta_row["grname"]).strip(),
                single=int(meta_row["single"]) if has_upper else -1,
                posted_reserve=float(meta_row["posted_reserve"]) if has_upper else float("nan"),
                ep_net=_readonly(ep),
                paid_cum=_readonly(_grid(rows, "paid_cum")),
                incurred_total=_readonly(_grid(rows, "incurred_total")),
                bulk=_readonly(_grid(rows, "bulk")),
            )
        )
    return records


def observe(record: CompanyRecord) -> ObservedTriangle:
    """Copy the upper triangle of ``record``; every lower cell becomes NaN."""
    return ObservedTriangle(
        vintage=record.vintage,
        line=record.line,
        grcode=record.grcode,
        ep_net=np.array(record.ep_net, copy=True),
        paid_cum=np.where(UPPER_MASK, record.paid_cum, np.nan),
        incurred_total=np.where(UPPER_MASK, record.incurred_total, np.nan),
        bulk=np.where(UPPER_MASK, record.bulk, np.nan),
    )


def reserve_targets(record: CompanyRecord) -> ReserveTargets:
    """Evaluation targets. This is the only function that reads the lower triangle."""
    rows = np.arange(N_AY)
    paid_latest = record.paid_cum[rows, LATEST_LAG - 1]
    paid_ult = record.paid_cum[:, N_LAG - 1]
    reserve = paid_ult - paid_latest  # R_1 = Paid_{1,10} - Paid_{1,10} = 0
    ep = record.ep_net
    return ReserveTargets(
        vintage=record.vintage,
        line=record.line,
        grcode=record.grcode,
        reserve=_readonly(reserve),
        reserve_lr=_readonly(reserve / ep),
        reserve_total=float(reserve.sum()),
        reserve_total_lr=float(reserve.sum() / ep.sum()),
        paid_latest=_readonly(paid_latest),
        paid_ultimate=_readonly(paid_ult),
        paid_cum_lower=_readonly(np.where(LOWER_MASK, record.paid_cum, np.nan)),
        incurred_total_lower=_readonly(np.where(LOWER_MASK, record.incurred_total, np.nan)),
        bulk_lower=_readonly(np.where(LOWER_MASK, record.bulk, np.nan)),
    )


# ---------------------------------------------------------------------------
# Features (AGENTS.md §2 token contract)
# ---------------------------------------------------------------------------

INCURRED_DEFINITIONS = ("case", "total")


def incurred_cum(obs: ObservedTriangle, definition: str = "case") -> np.ndarray:
    """Cumulative incurred on the upper triangle.

    ``case``  : reported (case) incurred = Part 2 incurred - Part 4 bulk & IBNR
                (Meyers 2012, CAS E-Forum; the Phase 0 default).
    ``total`` : Part 2 incurred as filed, which already contains the company's own
                bulk and IBNR reserve.
    """
    if not isinstance(obs, ObservedTriangle):
        raise TypeError("incurred_cum accepts only an ObservedTriangle")
    if definition == "case":
        out = obs.incurred_total - obs.bulk
    elif definition == "total":
        out = np.array(obs.incurred_total, copy=True)
    else:
        raise ValueError(f"incurred definition must be one of {INCURRED_DEFINITIONS}")
    return np.where(UPPER_MASK, out, np.nan)


def _incremental(cum: np.ndarray) -> np.ndarray:
    inc = np.array(cum, copy=True)
    inc[:, 1:] = cum[:, 1:] - cum[:, :-1]  # (i, j) - (i, j-1): both upper when (i, j) is upper
    return inc


def extract_features(obs: ObservedTriangle, incurred_definition: str = "case") -> np.ndarray:
    """Return the (55, 8) float32 token matrix of one observed triangle.

    Columns follow :data:`FEATURE_NAMES`; rows follow :data:`UPPER_INDEX` (i, then j).
    Every amount is divided by the premium of its own accident year, EP_i.
    """
    if not isinstance(obs, ObservedTriangle):
        raise TypeError("extract_features accepts only an ObservedTriangle (call observe() first)")
    ep = obs.ep_net[:, None]
    paid_cum_lr = np.where(UPPER_MASK, obs.paid_cum, np.nan) / ep
    inc_cum_lr = incurred_cum(obs, incurred_definition) / ep
    paid_inc_lr = _incremental(paid_cum_lr)
    inc_inc_lr = _incremental(inc_cum_lr)
    case_lr = inc_cum_lr - paid_cum_lr

    ii = UPPER_INDEX[:, 0]
    jj = UPPER_INDEX[:, 1]
    i1 = ii + 1.0
    j1 = jj + 1.0
    cols = (
        i1 / 10.0,
        j1 / 10.0,
        (i1 + j1) / 20.0,
        paid_inc_lr[ii, jj],
        paid_cum_lr[ii, jj],
        inc_inc_lr[ii, jj],
        inc_cum_lr[ii, jj],
        case_lr[ii, jj],
    )
    return np.stack(cols, axis=1).astype(np.float32)


def extract_features_batch(observed: list[ObservedTriangle], incurred_definition: str = "case") -> np.ndarray:
    if not observed:
        return np.zeros((0, N_OBS, N_FEATURES), dtype=np.float32)
    return np.stack([extract_features(o, incurred_definition) for o in observed], axis=0)


# ---------------------------------------------------------------------------
# Exclusion rules (frozen in Phase 0; they read only the observed triangle)
# ---------------------------------------------------------------------------

RULE_EP = "F1_ep_nonpositive_or_missing"
RULE_EMPTY = "F2_upper_empty_rate_above_threshold"
RULES = (RULE_EP, RULE_EMPTY)


@dataclasses.dataclass(frozen=True)
class FilterConfig:
    ep_min_exclusive: float = 0.0  # F1: exclude if any EP_i <= this value or EP_i is missing
    upper_empty_rate_max: float = 0.5  # F2: exclude if empty share of the 55 cells > this value


def upper_empty_cells(obs: ObservedTriangle) -> np.ndarray:
    """(10, 10) bool, True on upper cells that are absent from the file or carry no data
    at all (cumulative paid = Part 2 incurred = bulk & IBNR = 0)."""
    if not isinstance(obs, ObservedTriangle):
        raise TypeError("upper_empty_cells accepts only an ObservedTriangle")
    absent = np.isnan(obs.paid_cum) | np.isnan(obs.incurred_total) | np.isnan(obs.bulk)
    with np.errstate(invalid="ignore"):
        zero = (obs.paid_cum == 0) & (obs.incurred_total == 0) & (obs.bulk == 0)
    return (absent | zero) & UPPER_MASK


def upper_empty_rate(obs: ObservedTriangle) -> float:
    return float(upper_empty_cells(obs).sum()) / N_OBS


def exclusion_reason(obs: ObservedTriangle, cfg: FilterConfig) -> str | None:
    """Apply the rules in order and return the first that fires, or None if retained."""
    if not isinstance(obs, ObservedTriangle):
        raise TypeError("exclusion_reason accepts only an ObservedTriangle")
    ep = obs.ep_net
    if (~np.isfinite(ep)).any() or (ep <= cfg.ep_min_exclusive).any():
        return RULE_EP
    if upper_empty_rate(obs) > cfg.upper_empty_rate_max:
        return RULE_EMPTY
    return None


# ---------------------------------------------------------------------------
# Company-level split (one assignment per GRCODE across all lines and vintages)
# ---------------------------------------------------------------------------

SPLIT_VALIDATION = "validation"
SPLIT_TEST = "test"


def assign_company_split(
    strata: dict[tuple[str, str], list[int]],
    validation_fraction: float,
    seed: int,
    vintage_order: tuple[str, ...],
) -> dict[int, str]:
    """Assign each GRCODE to ``validation`` or ``test`` once, for every line and vintage.

    Strata are (vintage, line) pairs of retained companies. They are processed vintage by
    vintage in ``vintage_order`` and, within a vintage, from the smallest stratum to the
    largest. In each stratum the target is round(fraction * n) validation companies; the
    shortfall (after counting companies already assigned to validation by earlier strata)
    is drawn at random from the still-unassigned companies, and the other unassigned
    companies become test. Only GRCODEs and stratum sizes are used: no loss data.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    rng = np.random.default_rng(seed)
    assignment: dict[int, str] = {}
    for vintage in vintage_order:
        keys = sorted((k for k in strata if k[0] == vintage), key=lambda k: (len(strata[k]), k[1]))
        for key in keys:
            members = sorted(set(strata[key]))
            target = int(round(validation_fraction * len(members)))
            already = sum(assignment.get(g) == SPLIT_VALIDATION for g in members)
            free = [g for g in members if g not in assignment]
            need = min(max(target - already, 0), len(free))
            chosen = set(rng.permutation(np.asarray(free, dtype=np.int64))[:need].tolist()) if free else set()
            for g in free:
                assignment[g] = SPLIT_VALIDATION if g in chosen else SPLIT_TEST
    return assignment
