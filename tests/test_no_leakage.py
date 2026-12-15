"""Canary tests: nothing an estimator sees may depend on the lower triangle (i + j > 11).

Every test replaces the lower-triangle values with canaries (1e9, -1e9, NaN, inf or
random noise) and asserts that features, exclusion decisions, company diagnostics, the
company split and the saved ``observed/`` files are bit-for-bit unchanged. Positive
controls prove the canaries really reach the data: targets must change, and a
deliberately leaky normaliser must be caught by the same check.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.data import schedule_p as sp
from src.data.pipeline import build_phase0_dataset, load_observed, save_processed
from tests.conftest import random_record, with_lower

CANARIES = [1e9, -1e9, np.nan, np.inf]
N_SYNTHETIC = 200


def estimator_outputs(record: sp.CompanyRecord, incurred_definition: str) -> dict:
    obs = sp.observe(record)
    return {
        "features": sp.extract_features(obs, incurred_definition),
        "incurred": sp.incurred_cum(obs, incurred_definition),
        "empty_cells": sp.upper_empty_cells(obs),
        "empty_rate": sp.upper_empty_rate(obs),
        "reason": sp.exclusion_reason(obs, sp.FilterConfig()),
        "obs_paid": obs.paid_cum,
        "obs_incurred": obs.incurred_total,
        "obs_bulk": obs.bulk,
    }


def assert_same(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], np.ndarray):
            assert a[k].dtype == b[k].dtype, k
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)  # NaN == NaN here
        else:
            assert a[k] == b[k], k


# ---------------------------------------------------------------------------
# Geometry and the type barrier
# ---------------------------------------------------------------------------


def test_upper_triangle_geometry():
    i, j = np.meshgrid(np.arange(1, 11), np.arange(1, 11), indexing="ij")
    np.testing.assert_array_equal(sp.UPPER_MASK, i + j <= 11)
    assert sp.N_OBS == 55 and int(sp.LOWER_MASK.sum()) == 45
    assert not sp.UPPER_MASK.flags.writeable and not sp.LOWER_MASK.flags.writeable
    assert sp.UPPER_INDEX.shape == (55, 2)
    assert ((sp.UPPER_INDEX[:, 0] + 1) + (sp.UPPER_INDEX[:, 1] + 1) <= 11).all()
    np.testing.assert_array_equal(sp.LATEST_LAG, 11 - np.arange(1, 11))


def test_observed_triangle_refuses_lower_values():
    rec = random_record(np.random.default_rng(0))
    with pytest.raises(ValueError, match="lower-triangle"):
        sp.ObservedTriangle(rec.vintage, rec.line, rec.grcode, rec.ep_net, rec.paid_cum, rec.incurred_total, rec.bulk)


def test_observe_blanks_lower_and_keeps_upper():
    rec = random_record(np.random.default_rng(1))
    obs = sp.observe(rec)
    for name in ("paid_cum", "incurred_total", "bulk"):
        a = getattr(obs, name)
        assert np.isnan(a[sp.LOWER_MASK]).all()
        np.testing.assert_array_equal(a[sp.UPPER_MASK], getattr(rec, name)[sp.UPPER_MASK])
        assert not a.flags.writeable


@pytest.mark.parametrize("fn", [sp.extract_features, sp.incurred_cum, sp.upper_empty_cells, sp.upper_empty_rate])
def test_estimator_functions_refuse_full_records(fn):
    rec = random_record(np.random.default_rng(2))
    with pytest.raises(TypeError):
        fn(rec)


def test_exclusion_rule_refuses_full_records():
    rec = random_record(np.random.default_rng(3))
    with pytest.raises(TypeError):
        sp.exclusion_reason(rec, sp.FilterConfig())


# ---------------------------------------------------------------------------
# Canary on synthetic triangles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("incurred_definition", sp.INCURRED_DEFINITIONS)
@pytest.mark.parametrize("canary", CANARIES, ids=["1e9", "-1e9", "nan", "inf"])
def test_canary_synthetic(canary, incurred_definition):
    rng = np.random.default_rng(20261215)
    for k in range(N_SYNTHETIC):
        rec = random_record(rng, grcode=k)
        base = estimator_outputs(rec, incurred_definition)
        assert_same(base, estimator_outputs(with_lower(rec, canary), incurred_definition))


def test_canary_random_noise_lower_triangle():
    rng = np.random.default_rng(7)
    for k in range(N_SYNTHETIC):
        rec = random_record(rng, grcode=k)
        noise = rng.normal(0, 1e7, size=(10, 10))
        assert_same(estimator_outputs(rec, "case"), estimator_outputs(with_lower(rec, noise), "case"))


def test_canary_features_are_finite_and_float32():
    rng = np.random.default_rng(11)
    for k in range(50):
        f = sp.extract_features(sp.observe(with_lower(random_record(rng, grcode=k), np.inf)))
        assert f.dtype == np.float32 and f.shape == (55, 8)
        assert np.isfinite(f).all()


def test_no_cross_company_statistics():
    """Features of a company do not depend on which other companies are in the batch."""
    rng = np.random.default_rng(5)
    recs = [random_record(rng, grcode=k) for k in range(30)]
    obs = [sp.observe(r) for r in recs]
    batch = sp.extract_features_batch(obs)
    for k, o in enumerate(obs):
        np.testing.assert_array_equal(batch[k], sp.extract_features(o))
    np.testing.assert_array_equal(sp.extract_features_batch(obs[::-1])[::-1], batch)


# ---------------------------------------------------------------------------
# Positive controls: the canary is live
# ---------------------------------------------------------------------------


def test_positive_control_targets_see_the_canary():
    rec = random_record(np.random.default_rng(13))
    t0 = sp.reserve_targets(rec)
    t1 = sp.reserve_targets(with_lower(rec, 1e9))
    assert not np.array_equal(t0.reserve, t1.reserve)
    assert t1.reserve[1:].min() > 1e8  # every R_i, i >= 2, now carries the canary
    assert t0.reserve[0] == 0.0 and t1.reserve[0] == 0.0  # AY 1 is fully observed


def test_positive_control_leaky_normaliser_is_caught():
    """A normaliser that scales by a full-matrix statistic must fail the same check."""

    def leaky_features(record: sp.CompanyRecord) -> np.ndarray:
        scale = np.nanmax(np.abs(record.paid_cum))  # touches the lower triangle
        return (np.where(sp.UPPER_MASK, record.paid_cum, np.nan) / scale)[sp.UPPER_MASK].astype(np.float32)

    rec = random_record(np.random.default_rng(17))
    assert not np.array_equal(leaky_features(rec), leaky_features(with_lower(rec, 1e9)))


# ---------------------------------------------------------------------------
# Canary on the real CAS files, end to end (loader -> filters -> split -> features -> files)
# ---------------------------------------------------------------------------

KEY_COLUMNS = {"GRCODE", "GRNAME", "AccidentYear", "DevelopmentYear", "DevelopmentLag"}


def _write_canary_copy(cfg, dest, canary: float) -> int:
    n_cells = 0
    for vintage in cfg.vintages:
        (dest / vintage).mkdir(parents=True, exist_ok=True)
        first_ay = sp.VINTAGES[vintage]["first_ay"]
        for line in cfg.lines:
            src = sp.raw_file(cfg.raw_dir, vintage, line)
            df = pd.read_csv(src)
            lower = (df["AccidentYear"] - first_ay + 1) + df["DevelopmentLag"] > 11
            value_cols = [c for c in df.columns if c not in KEY_COLUMNS]
            df[value_cols] = df[value_cols].astype(float)
            df.loc[lower, value_cols] = canary  # losses, premiums, posted reserve, Single flag
            df.to_csv(dest / vintage / src.name, index=False)
            n_cells += int(lower.sum())
    return n_cells


@pytest.mark.parametrize("canary", [1e9, np.nan], ids=["1e9", "nan"])
def test_canary_real_data_end_to_end(phase0_cfg, phase0_dataset, tmp_path, canary):
    raw_copy = tmp_path / "raw"
    n_cells = _write_canary_copy(phase0_cfg, raw_copy, canary)
    assert n_cells > 50_000  # every lower-triangle row of both vintages was overwritten
    cfg_c = dataclasses.replace(phase0_cfg, raw_dir=raw_copy, processed_dir=tmp_path / "processed")
    ds_c = build_phase0_dataset(cfg_c)
    ds_0 = phase0_dataset

    pd.testing.assert_frame_equal(ds_0.companies, ds_c.companies)  # diagnostics, exclusions, split labels
    assert ds_0.split == ds_c.split
    assert ds_0.observed.keys() == ds_c.observed.keys()
    for key in ds_0.observed:
        assert [o.grcode for o in ds_0.observed[key]] == [o.grcode for o in ds_c.observed[key]]
        np.testing.assert_array_equal(ds_0.features[key], ds_c.features[key], err_msg=str(key))
        for o0, oc in zip(ds_0.observed[key], ds_c.observed[key]):
            for name in ("ep_net", "paid_cum", "incurred_total", "bulk"):
                np.testing.assert_array_equal(getattr(o0, name), getattr(oc, name))

    # positive control: the lower triangle really carried the canary
    changed = 0
    for key in ds_0.targets:
        r0 = np.stack([t.reserve for t in ds_0.targets[key]])
        rc = np.stack([t.reserve for t in ds_c.targets[key]])
        changed += int((~np.isclose(r0[:, 1:], rc[:, 1:], equal_nan=False)).all())
    assert changed == len(ds_0.targets)

    # the saved observed/ files are identical as well
    cfg_0 = dataclasses.replace(phase0_cfg, processed_dir=tmp_path / "processed_base")
    save_processed(ds_0, cfg_0)
    save_processed(ds_c, cfg_c)
    for vintage, line in ds_0.observed:
        a = load_observed(cfg_0.processed_dir, vintage, line)
        b = load_observed(cfg_c.processed_dir, vintage, line)
        assert a.keys() == b.keys()
        for k in a:
            np.testing.assert_array_equal(a[k], b[k], err_msg=f"{vintage}/{line}/{k}")


def test_saved_observed_files_hold_no_lower_triangle(phase0_cfg, phase0_dataset, tmp_path):
    cfg = dataclasses.replace(phase0_cfg, processed_dir=tmp_path / "processed")
    save_processed(phase0_dataset, cfg)
    target_keys = {"reserve", "reserve_lr", "reserve_total", "reserve_total_lr", "paid_ultimate",
                   "paid_cum_lower", "incurred_total_lower", "bulk_lower"}
    for vintage, line in phase0_dataset.observed:
        z = load_observed(cfg.processed_dir, vintage, line)
        assert not target_keys & set(z), "target arrays must live in targets/, not observed/"
        for name in ("paid_cum", "incurred_total", "bulk"):
            assert np.isnan(z[name][:, sp.LOWER_MASK]).all()
            assert np.isfinite(z[name][:, sp.UPPER_MASK]).all()
        assert (cfg.processed_dir / vintage / "targets" / f"{line}.npz").exists()
