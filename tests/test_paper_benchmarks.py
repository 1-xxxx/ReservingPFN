"""Tests of the post hoc benchmark comparisons A1-A3 (docs/paper_benchmarks_plan.md): rule R2 selection, leakage
canaries, the CCL likelihood and gradient, the A1 widening objective and the TabPFN draw construction."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from scripts.paper_benchmarks_common import assert_validation, save_once, select
from scripts.run_paper_a1_calibration import crps_curve, widen
from src.baselines.ccl import CCLModel, CorrelatedChainLadder, ma1_cov, reserve_draws_lr
from src.baselines.tabpfn_reserving import fa_frames, fa_total, fb_categorical, fb_row, quantile_levels
from src.data import schedule_p as sp
from src.eval.metrics import crps_from_samples
from tests.conftest import random_record, with_lower

CANARIES = (1e9, -1e9, np.nan, 0.0)


# ---------------------------------------------------------------- rule R2
def test_select_keeps_validation_only():
    meta = pd.DataFrame({"split": ["validation", "test", "validation"], "grcode": [1, 2, 3]})
    o, m = select(["a", "b", "c"], meta, validation_only=True)
    assert o == ["a", "c"] and set(m.split) == {"validation"}


def test_assert_validation_rejects_test_rows():
    with pytest.raises(AssertionError, match="R2"):
        assert_validation(pd.DataFrame({"split": ["validation", "test"]}))
    with pytest.raises(AssertionError):
        assert_validation(pd.DataFrame({"split": []}))


def test_save_once_refuses_to_overwrite(tmp_path):
    p = tmp_path / "pred.npz"
    info = save_once(p, {"x": 1}, a=np.arange(3))
    assert len(info["predictions_sha256"]) == 64
    with pytest.raises(SystemExit, match="once"):
        save_once(p, {"x": 1}, a=np.arange(3))


# ---------------------------------------------------------------- CCL likelihood and gradient
def _positive_record(rng: np.random.Generator, grcode: int) -> sp.CompanyRecord:
    """Synthetic record whose case incurred is positive everywhere (no cell left out)."""
    import dataclasses
    rec = random_record(rng, grcode=grcode)
    return dataclasses.replace(rec, incurred_total=np.abs(rec.incurred_total) + 1.0, bulk=np.zeros((10, 10)))


def _conditional_ll(m: CCLModel, alpha, beta, s2, rho) -> float:
    """Meyers' recursion mu_{w,d} = alpha_w + beta_d + rho (log C_{w-1,d} - mu_{w-1,d})."""
    ll = 0.0
    for d in range(10):
        prev = 0.0
        for w in range(10 - d):
            mu = alpha[w] + beta[d] + rho * prev
            r = m.y[w, d] - mu
            ll += -0.5 * (math.log(2 * math.pi * s2[d]) + r * r / s2[d])
            prev = r
    return ll


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ccl_likelihood_equals_meyers_recursion_without_left_out_cells(seed):
    rng = np.random.default_rng(seed)
    m = CCLModel(sp.observe(_positive_record(rng, seed)))
    assert m.n_excluded == 0
    q = m.initial_point() + rng.normal(0, 0.3, m.dim)
    _, a, b, s2, rho = m.constrained(q)
    assert m.loglik(a[0], b[0], s2[0], rho[0])[0] == pytest.approx(_conditional_ll(m, a[0], b[0], s2[0], rho[0]), rel=1e-10)


def test_ccl_left_out_cells_use_the_exact_gaussian_marginal():
    rng = np.random.default_rng(7)
    rec = random_record(rng, grcode=7)
    inc = rec.incurred_total.copy()
    inc[3, 2] = inc[0, 5] = -1.0  # left out of the likelihood (case incurred <= 0)
    import dataclasses
    rec = dataclasses.replace(rec, incurred_total=inc, bulk=np.zeros((10, 10)))
    m = CCLModel(sp.observe(rec))
    assert not m.use[3, 2] and not m.use[0, 5]
    q = m.initial_point() + rng.normal(0, 0.3, m.dim)
    _, a, b, s2, rho = m.constrained(q)
    a, b, s2, rho = a[0], b[0], s2[0], rho[0]
    ref = 0.0
    for d in range(10):
        rows = np.where(m.use[:, d])[0]
        if rows.size:
            cov = s2[d] * ma1_cov(rho)[np.ix_(rows, rows)]
            ref += stats.multivariate_normal(a[rows] + b[d], cov).logpdf(m.y[rows, d])
    assert m.loglik(a, b, s2, rho)[0] == pytest.approx(ref, rel=1e-10)


@pytest.mark.parametrize("prior", ["monograph", "hierarchical"])
def test_ccl_gradient_matches_finite_differences(prior):
    rng = np.random.default_rng(11)
    m = CCLModel(sp.observe(random_record(rng, grcode=11)), prior)
    for _ in range(3):
        q = m.initial_point() + rng.normal(0, 0.3, m.dim)
        lp, g = m.logp_grad(q)
        h = 1e-6
        fd = np.array([(m.logp_grad(q + h * e)[0] - m.logp_grad(q - h * e)[0]) / (2 * h) for e in np.eye(m.dim)])
        assert np.all(np.isfinite(g)) and np.max(np.abs(fd - g) / (1 + np.abs(g))) < 1e-5


def test_ccl_canary_lower_triangle_does_not_change_the_forecast():
    rng = np.random.default_rng(5)
    rec = random_record(rng, grcode=5)
    ccl = CorrelatedChainLadder(n_chains=1, n_warmup=30, n_draws=20, seed=1)
    base = ccl.fit(sp.observe(rec))
    for c in CANARIES:
        other = ccl.fit(sp.observe(with_lower(rec, c)))
        assert np.array_equal(base["u_lr"], other["u_lr"], equal_nan=True)
        assert base["lat_lr"] == other["lat_lr"] and base["cl_lr"] == other["cl_lr"]


def test_ccl_failure_rule_fewer_than_five_positive_cells():
    rng = np.random.default_rng(9)
    rec = random_record(rng, grcode=9)
    import dataclasses
    rec = dataclasses.replace(rec, incurred_total=np.zeros((10, 10)), bulk=np.zeros((10, 10)))
    out = CorrelatedChainLadder(n_chains=1, n_warmup=10, n_draws=10).fit(sp.observe(rec))
    assert out["status"] == "failed" and np.isnan(out["u_lr"]).all()


def test_reserve_versions():
    u = np.array([1.0, 2.0, np.inf, np.nan])
    assert np.allclose(reserve_draws_lr(u, 0.5, 1.0), [0.5, 1.5])
    assert np.allclose(reserve_draws_lr(u, 0.5, 0.9), [0.4, 1.3])


# ---------------------------------------------------------------- A1 widening
def test_crps_curve_equals_sample_crps_of_widened_draws():
    rng = np.random.default_rng(3)
    x = rng.lognormal(0, 1, 501)
    grid = np.array([0.5, 1.0, 1.37, 2.0])
    curve = crps_curve(x, 1.2, grid)
    for s, c in zip(grid, curve):
        assert c == pytest.approx(crps_from_samples(widen(x, s), 1.2), rel=1e-10)
    assert crps_curve(np.array([2.0]), 1.0, grid) == pytest.approx(np.ones(4))
    assert np.array_equal(widen(x, 1.0), x)


# ---------------------------------------------------------------- TabPFN features and draws
@pytest.mark.parametrize("fset", ["base", "ay"])
def test_tabpfn_fa_canary(fset):
    rng = np.random.default_rng(21)
    for k in range(5):
        rec = random_record(rng, grcode=k)
        base = fa_frames(sp.observe(rec), fset)
        assert base[2].shape[0] == 45 and base[0].shape[0] <= 55
        for c in CANARIES:
            other = fa_frames(sp.observe(with_lower(rec, c)), fset)
            for a, b in zip(base, other):
                assert np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("fset", ["full", "diag"])
def test_tabpfn_fb_canary(fset):
    rng = np.random.default_rng(22)
    rec = random_record(rng, grcode=3)
    base = fb_row(sp.observe(rec), fset)
    assert base.shape[0] == fb_categorical(fset)[1] + 1
    for c in CANARIES:
        assert np.array_equal(base, fb_row(sp.observe(with_lower(rec, c)), fset), equal_nan=True)


def test_fa_total_marginals_and_comonotone_sum():
    rng = np.random.default_rng(4)
    q = np.sort(rng.normal(size=(1000, 45)), axis=0)
    w = rng.uniform(0, 0.1, 45)
    com = fa_total(q, w, None)
    assert np.allclose(com, q @ w) and np.all(np.diff(com) >= -1e-12)
    ind = fa_total(q, w, np.random.default_rng(1))
    assert ind.mean() == pytest.approx(com.mean()) and ind.std() < com.std()
    assert np.array_equal(ind, fa_total(q, w, np.random.default_rng(1)))
    assert np.allclose(quantile_levels(4), [0.125, 0.375, 0.625, 0.875])


def test_tabpfn_end_to_end_canary_when_installed():
    pytest.importorskip("tabpfn")
    from src.baselines.tabpfn_reserving import make_regressor, predict_quantiles
    rng = np.random.default_rng(23)
    rec = random_record(rng, grcode=4)
    outs = []
    for r in (rec, with_lower(rec, 1e9)):
        x, y, xq, _ = fa_frames(sp.observe(r), "ay")
        reg = make_regressor(2, 0)
        reg.fit(x, y)
        outs.append(predict_quantiles(reg, xq, 50))
    assert np.array_equal(outs[0], outs[1])
