"""Formula, loader, filter and split tests for the Phase 0 data contract."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import schedule_p as sp
from src.data.pipeline import Phase0Config, split_table
from tests.conftest import ROOT, load_config_dict, random_record


def hand_record() -> sp.CompanyRecord:
    """Triangle with round numbers: Paid_{i,j} = 10 * i * j, bulk = 5, incurred = paid + 20 + bulk."""
    i, j = np.meshgrid(np.arange(1, 11), np.arange(1, 11), indexing="ij")
    paid = 10.0 * i * j
    bulk = np.full((10, 10), 5.0)
    incurred = paid + 20.0 + bulk
    ep = 100.0 * np.arange(1, 11)
    return sp.CompanyRecord("cas_1988_1997", "ppauto", 1, "hand", 1, 0.0, ep, paid, incurred, bulk)


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------


def test_token_order_and_position_features():
    f = sp.extract_features(sp.observe(hand_record()))
    assert f.shape == (55, 8) and f.dtype == np.float32
    i1 = sp.UPPER_INDEX[:, 0] + 1.0
    j1 = sp.UPPER_INDEX[:, 1] + 1.0
    np.testing.assert_allclose(f[:, 0], i1 / 10)
    np.testing.assert_allclose(f[:, 1], j1 / 10)
    np.testing.assert_allclose(f[:, 2], (i1 + j1) / 20)
    # first tokens are AY 1 lags 1..10, then AY 2 lags 1..9, ...
    assert list(zip(i1[:11].astype(int), j1[:11].astype(int))) == [(1, j) for j in range(1, 11)] + [(2, 1)]


def test_loss_ratio_features_by_hand():
    f = sp.extract_features(sp.observe(hand_record()), "case")
    for k, (i0, j0) in enumerate(sp.UPPER_INDEX):
        i, j = i0 + 1, j0 + 1
        ep = 100.0 * i
        paid_cum = 10.0 * i * j
        paid_inc = 10.0 * i if j > 1 else paid_cum
        case_cum = paid_cum + 20.0  # incurred - bulk
        case_inc = 10.0 * i if j > 1 else case_cum
        expected = [paid_inc / ep, paid_cum / ep, case_inc / ep, case_cum / ep, 20.0 / ep]
        np.testing.assert_allclose(f[k, 3:], expected, rtol=1e-6, err_msg=f"token ({i},{j})")


def test_total_incurred_definition_keeps_bulk():
    obs = sp.observe(hand_record())
    np.testing.assert_allclose(sp.incurred_cum(obs, "total") - sp.incurred_cum(obs, "case"),
                               np.where(sp.UPPER_MASK, 5.0, np.nan))
    f_total = sp.extract_features(obs, "total")
    f_case = sp.extract_features(obs, "case")
    np.testing.assert_allclose(f_total[:, 7] - f_case[:, 7], 5.0 / (100.0 * (sp.UPPER_INDEX[:, 0] + 1)), rtol=1e-5)
    with pytest.raises(ValueError):
        sp.incurred_cum(obs, "reported")


def test_case_reserve_equals_incurred_minus_paid():
    rng = np.random.default_rng(3)
    for k in range(50):
        f = sp.extract_features(sp.observe(random_record(rng, grcode=k)))
        np.testing.assert_allclose(f[:, 7], f[:, 6] - f[:, 4], rtol=1e-5, atol=1e-6)


def test_premium_normalisation_is_scale_free():
    rec = random_record(np.random.default_rng(9))
    scaled = dataclasses.replace(
        rec, ep_net=rec.ep_net * 1000, paid_cum=rec.paid_cum * 1000,
        incurred_total=rec.incurred_total * 1000, bulk=rec.bulk * 1000,
    )
    np.testing.assert_allclose(sp.extract_features(sp.observe(rec)), sp.extract_features(sp.observe(scaled)), rtol=1e-6)


def test_reserve_targets_by_hand():
    t = sp.reserve_targets(hand_record())
    i = np.arange(1, 11)
    expected = 10.0 * i * 10 - 10.0 * i * (11 - i)  # Paid_{i,10} - Paid_{i,11-i}
    np.testing.assert_allclose(t.reserve, expected)
    assert t.reserve[0] == 0.0
    np.testing.assert_allclose(t.reserve_lr, expected / (100.0 * i))
    assert t.reserve_total == pytest.approx(expected.sum())
    assert t.reserve_total_lr == pytest.approx(expected.sum() / (100.0 * i).sum())
    np.testing.assert_allclose(t.paid_latest, 10.0 * i * (11 - i))
    assert np.isnan(t.paid_cum_lower[sp.UPPER_MASK]).all()


# ---------------------------------------------------------------------------
# Exclusion rules
# ---------------------------------------------------------------------------


def _with_empty_cells(n_empty: int) -> sp.ObservedTriangle:
    rec = hand_record()
    paid, inc, bulk = (np.array(a, copy=True) for a in (rec.paid_cum, rec.incurred_total, rec.bulk))
    for i0, j0 in sp.UPPER_INDEX[::-1][:n_empty]:
        paid[i0, j0] = inc[i0, j0] = bulk[i0, j0] = 0.0
    return sp.observe(dataclasses.replace(rec, paid_cum=paid, incurred_total=inc, bulk=bulk))


def test_empty_threshold_boundary():
    cfg = sp.FilterConfig()
    assert sp.exclusion_reason(_with_empty_cells(27), cfg) is None  # 27/55 = 49.1%
    assert sp.exclusion_reason(_with_empty_cells(28), cfg) == sp.RULE_EMPTY  # 28/55 = 50.9%


def test_partial_zero_cell_is_not_empty():
    rec = hand_record()
    paid = np.array(rec.paid_cum, copy=True)
    paid[9, 0] = 0.0  # no payment yet, but incurred > 0: a real observation
    assert not sp.upper_empty_cells(sp.observe(dataclasses.replace(rec, paid_cum=paid))).any()


@pytest.mark.parametrize("bad_ep", [0.0, -5.0, np.nan])
def test_premium_rule_fires_first(bad_ep):
    obs = _with_empty_cells(40)
    ep = np.array(obs.ep_net, copy=True)
    ep[3] = bad_ep
    obs = dataclasses.replace(obs, ep_net=ep)
    assert sp.exclusion_reason(obs, sp.FilterConfig()) == sp.RULE_EP


def test_absent_rows_count_as_empty():
    rec = hand_record()
    paid = np.array(rec.paid_cum, copy=True)
    paid[0, :] = np.nan
    assert sp.upper_empty_cells(sp.observe(dataclasses.replace(rec, paid_cum=paid))).sum() == 10


# ---------------------------------------------------------------------------
# Loader against the real files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "vintage, grcode, ay, values",
    [
        ("cas_1988_1997", 43, 1988, dict(incurred_total=607, paid_cum=133, bulk=226, ep_net=895)),
        ("cas_1998_2007", 43, 1998, dict(incurred_total=50320, paid_cum=12762, bulk=21720, ep_net=60638)),
    ],
)
def test_loader_reads_known_cells(phase0_cfg, vintage, grcode, ay, values):
    df = sp.load_raw(phase0_cfg.raw_dir, vintage, "ppauto")
    assert set(sp.CANONICAL_COLUMNS) <= set(df.columns)
    row = df[(df.grcode == grcode) & (df.accident_year == ay) & (df.lag == 1)].iloc[0]
    for k, v in values.items():
        assert row[k] == v, k
    rec = next(r for r in sp.build_records(df) if r.grcode == grcode)
    assert rec.paid_cum[0, 0] == values["paid_cum"] and rec.ep_net[0] == values["ep_net"]


def test_loader_handles_all_files(phase0_cfg):
    for vintage in phase0_cfg.vintages:
        for line in phase0_cfg.lines:
            df = sp.load_raw(phase0_cfg.raw_dir, vintage, line)
            recs = sp.build_records(df)
            assert len(recs) == df.grcode.nunique() > 0
            if vintage == "cas_1988_1997":
                assert (df.groupby("grcode").size() == 100).all()


def test_loader_rejects_inconsistent_keys(tmp_path):
    good = ROOT / "data" / "raw" / "cas_1988_1997" / "medmal_pos.csv"
    df = pd.read_csv(good)
    (tmp_path / "cas_1988_1997").mkdir()
    bad = df.copy()
    bad.loc[0, "DevelopmentYear"] += 1
    bad.to_csv(tmp_path / "cas_1988_1997" / "medmal_pos.csv", index=False)
    with pytest.raises(ValueError, match="DevelopmentYear"):
        sp.load_raw(tmp_path, "cas_1988_1997", "medmal")
    pd.concat([df, df.iloc[[0]]]).to_csv(tmp_path / "cas_1988_1997" / "medmal_pos.csv", index=False)
    with pytest.raises(ValueError, match="duplicated"):
        sp.load_raw(tmp_path, "cas_1988_1997", "medmal")


# ---------------------------------------------------------------------------
# Retained data, split and config
# ---------------------------------------------------------------------------


def test_retained_companies_are_complete(phase0_dataset):
    for key, obs in phase0_dataset.observed.items():
        assert obs, key
        for o in obs:
            assert (o.ep_net > 0).all()
            assert np.isfinite(o.paid_cum[sp.UPPER_MASK]).all()
        for t in phase0_dataset.targets[key]:
            assert np.isfinite(t.reserve).all() and np.isfinite(t.paid_cum_lower[sp.LOWER_MASK]).all()
        assert np.isfinite(phase0_dataset.features[key]).all()


def test_split_is_disjoint_stratified_and_deterministic(phase0_cfg, phase0_dataset):
    ds = phase0_dataset
    assert set(ds.split.values()) == {sp.SPLIT_VALIDATION, sp.SPLIT_TEST}
    retained = ds.companies[ds.companies.status == "retained"]
    assert set(retained.grcode) == set(ds.split)
    # one label per GRCODE across lines and vintages
    assert (retained.groupby("grcode")["split"].nunique() == 1).all()
    for (vintage, line), x in retained.groupby(["vintage", "line"]):
        share = (x.split == sp.SPLIT_VALIDATION).mean()
        assert 0.08 <= share <= 0.25, (vintage, line, share)
    strata = {k: [o.grcode for o in v] for k, v in ds.observed.items()}
    again = sp.assign_company_split(strata, phase0_cfg.validation_fraction, phase0_cfg.split_seed, phase0_cfg.vintages)
    assert again == ds.split


def test_primary_split_does_not_depend_on_secondary_vintage(phase0_cfg, phase0_dataset):
    primary = phase0_cfg.vintages[0]
    strata = {k: [o.grcode for o in v] for k, v in phase0_dataset.observed.items() if k[0] == primary}
    alone = sp.assign_company_split(strata, phase0_cfg.validation_fraction, phase0_cfg.split_seed, (primary,))
    for g, s in alone.items():
        assert phase0_dataset.split[g] == s


def test_frozen_split_file_matches(phase0_cfg, phase0_dataset):
    if not phase0_cfg.split_file.exists():
        pytest.skip("split file not generated yet (run scripts/run_phase0.py)")
    frozen = pd.read_csv(phase0_cfg.split_file)
    pd.testing.assert_frame_equal(frozen, split_table(phase0_dataset.split))


def test_config_locks_contract():
    d = load_config_dict()
    assert d["split"]["scheme"] == "company_holdout" and d["split"]["validation_fraction"] == 0.15
    assert d["filters"] == {"ep_min_exclusive": 0.0, "upper_empty_rate_max": 0.5}
    assert d["data"]["incurred_definition"] == "case"
    bad = dict(d, split=dict(d["split"], scheme="kfold"))
    with pytest.raises(ValueError):
        Phase0Config.from_dict(bad, Path("."))
    bad = dict(d, data=dict(d["data"], lines=["ppauto"]))
    with pytest.raises(ValueError):
        Phase0Config.from_dict(bad, Path("."))
