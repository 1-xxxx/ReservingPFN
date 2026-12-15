"""Phase 1 baselines: reference values, determinism, time consistency and the type barrier."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import norm

from src.baselines.base import STATUS_FAILED, STATUS_FALLBACK, STATUS_OK, STATUS_WARNING
from src.baselines.bayesian_reserving import D as CSR_DIM
from src.baselines.bayesian_reserving import BayesianCSR, CSRModel
from src.baselines.bf import BFPrior, BornhuetterFerguson, cdf_to_ultimate, company_cl_elr, fit_bf_prior
from src.baselines.mack_cl import MackChainLadder, fit_chain_ladder, mack
from src.baselines.deep_triangle import CAL, DeepTriangle, DeepTriangleConfig, build_sequences
from src.baselines.nuts import ess, run_chain, split_rhat, warmup_schedule
from src.baselines.odp_bootstrap import OdpBootstrap, odp_setup
from src.data import schedule_p as sp
from src.eval.metrics import company_metrics, crps_from_samples
from tests.conftest import random_record, with_lower

ROOT = Path(__file__).resolve().parents[1]
STATUSES = {STATUS_OK, STATUS_WARNING, STATUS_FALLBACK, STATUS_FAILED}
FAST_BAYES = dict(n_chains=2, n_warmup=150, n_draws=100)


def _sample_triangle(name: str) -> np.ndarray:
    cl = pytest.importorskip("chainladder")
    return np.asarray(cl.load_sample(name).values[0, 0], dtype=np.float64)


def _as_observed(cum: np.ndarray, ep: float = 1.0, line: str = "ppauto", grcode: int = 1) -> sp.ObservedTriangle:
    upper = np.where(sp.UPPER_MASK, cum, np.nan)
    return sp.ObservedTriangle("cas_1988_1997", line, grcode, np.full(10, float(ep)), upper, upper.copy(),
                               np.where(sp.UPPER_MASK, 0.0, np.nan))


def _synthetic_observed(seed: int, line: str = "ppauto", grcode: int = 1) -> sp.ObservedTriangle:
    return sp.observe(random_record(np.random.default_rng(seed), grcode=grcode, line=line))


# ---------------------------------------------------------------- chain ladder / Mack
@pytest.mark.parametrize("name, ibnr, se", [("raa", 52135.2, 26909.0), ("genins", 18680855.6, 2447094.9)])
def test_mack_matches_published_values(name, ibnr, se):
    res = mack(_sample_triangle(name))
    assert res.fit.ay_reserve.sum() == pytest.approx(ibnr, abs=0.1)
    assert math.sqrt(res.total_mse) == pytest.approx(se, abs=0.1)


@pytest.mark.parametrize("name", ["raa", "genins"])
def test_mack_matches_chainladder_package(name):
    cl = pytest.importorskip("chainladder")
    tri = cl.load_sample(name)
    ref = cl.MackChainladder().fit(cl.Development(sigma_interpolation="mack").fit_transform(tri))
    res = mack(_sample_triangle(name))
    np.testing.assert_allclose(res.fit.ay_reserve.sum(), float(ref.ibnr_.sum()), rtol=1e-9)
    np.testing.assert_allclose(math.sqrt(res.total_mse), float(ref.total_mack_std_err_.values.ravel()[-1]), rtol=1e-6)


def test_mack_predictive_mean_is_cl_reserve():
    obs = _as_observed(_sample_triangle("genins"))
    p = MackChainLadder(n_samples=20000, seed=3).predict(obs)
    assert p.point == pytest.approx(18680855.6, abs=0.1)
    assert p.total_samples.mean() == pytest.approx(p.point, rel=0.02)
    assert p.total_samples.std() == pytest.approx(2447094.9, rel=0.03)


# ---------------------------------------------------------------- ODP bootstrap
def test_odp_scale_parameter_genins():
    """England & Verrall (2002) report phi = 52,601 for the Taylor-Ashe triangle."""
    setup = odp_setup(_sample_triangle("genins"))
    assert not setup.failed
    assert setup.phi == pytest.approx(52601.4, rel=1e-4)


def test_odp_point_is_cl_and_bootstrap_centred():
    obs = _as_observed(_sample_triangle("genins"))
    p = OdpBootstrap(n_boot=2000, seed=11).predict(obs)
    assert p.point == pytest.approx(18680855.6, abs=0.1)
    assert p.total_samples.mean() == pytest.approx(p.point, rel=0.05)
    # E&V 2002 bootstrap prediction error ~ 3.0M for this triangle (16% of the reserve)
    assert 2.6e6 < p.total_samples.std() < 3.4e6


def test_odp_deterministic_per_company():
    obs = _as_observed(_sample_triangle("raa"))
    a = OdpBootstrap(n_boot=300, seed=5).predict(obs)
    b = OdpBootstrap(n_boot=300, seed=5).predict(obs)
    c = OdpBootstrap(n_boot=300, seed=6).predict(obs)
    np.testing.assert_array_equal(a.total_samples, b.total_samples)
    assert not np.array_equal(a.total_samples, c.total_samples)


# ---------------------------------------------------------------- BF
def test_bf_point_formula():
    obs = _synthetic_observed(1)
    prior = BFPrior("ppauto", elr=0.7, log_sd=0.1, n_peers=5, peer_grcodes=(1, 2, 3, 4, 5))
    p = BornhuetterFerguson({"ppauto": prior}, n_boot=200, seed=1).predict(obs)
    F = cdf_to_ultimate(fit_chain_ladder(obs.paid_cum).factors)
    expected = np.where(F > 0, obs.ep_net * 0.7 * (1 - 1 / np.where(F > 0, F, 1.0)), 0.0)
    expected[0] = 0.0
    np.testing.assert_allclose(p.ay_point, expected, rtol=1e-12)
    assert p.point == pytest.approx(expected.sum())


def test_bf_prior_uses_only_given_peers_of_the_line():
    peers = [_synthetic_observed(s, "ppauto", 100 + s) for s in range(7)]
    peers += [_synthetic_observed(50, "wkcomp", 999)]
    pr = fit_bf_prior(peers, "ppauto")
    elrs = np.array([company_cl_elr(p) for p in peers[:7]])
    assert pr.elr == pytest.approx(float(np.median(elrs[elrs > 0])))
    assert pr.n_peers == 7 and 999 not in pr.peer_grcodes


# ---------------------------------------------------------------- NUTS and Bayesian CSR
def test_warmup_schedule_matches_stan():
    assert warmup_schedule(1000) == (75, [99, 149, 249, 449, 949])


def test_nuts_recovers_correlated_gaussian():
    rng = np.random.default_rng(0)
    dim = 6
    a = rng.standard_normal((dim, dim))
    cov = a @ a.T / dim + np.diag(np.logspace(-2, 1, dim))
    prec, mean = np.linalg.inv(cov), np.arange(dim, dtype=float)

    def f(q):
        d = q - mean
        return -0.5 * d @ prec @ d, -prec @ d

    chains = [run_chain(f, rng.standard_normal(dim), np.random.default_rng(k), 500, 1000) for k in range(4)]
    draws = np.stack([c.draws for c in chains])
    flat = draws.reshape(-1, dim)
    z = (flat.mean(0) - mean) / np.sqrt(np.diag(cov) / 1000.0)  # conservative ESS 1000
    assert np.all(np.abs(z) < 4.0)
    np.testing.assert_allclose(flat.var(0) / np.diag(cov), 1.0, atol=0.12)
    assert max(split_rhat(draws[:, :, j]) for j in range(dim)) < 1.02
    assert min(ess(draws[:, :, j]) for j in range(dim)) > 400
    assert sum(c.n_divergent for c in chains) == 0


def test_split_rhat_detects_non_mixing():
    rng = np.random.default_rng(1)
    good = rng.standard_normal((4, 500))
    bad = good + np.array([0.0, 0.0, 0.0, 3.0])[:, None]
    assert split_rhat(good) < 1.01
    assert split_rhat(bad) > 1.1


@pytest.mark.parametrize("trend", [True, False])
def test_csr_gradient_matches_finite_differences(trend):
    obs = _synthetic_observed(3)
    model = CSRModel(obs, settlement_trend=trend)
    rng = np.random.default_rng(0)
    for _ in range(3):
        q = model.initial_point(obs) + rng.uniform(-1.5, 1.5, CSR_DIM)
        q[30] = 0.02 * rng.standard_normal()
        lp, g = model.logp_grad(q)
        assert math.isfinite(lp)
        fd = np.array([(model.logp_grad(q + e)[0] - model.logp_grad(q - e)[0]) / 2e-6
                       for e in np.eye(CSR_DIM) * 1e-6])
        np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-4)


def test_csr_recovers_reserve_on_data_from_its_own_model():
    """Simulate a triangle from the CSR model (gamma = 0) and check the predictive covers the truth."""
    rng = np.random.default_rng(7)
    ep = np.full(10, 1000.0)
    beta = np.append(np.log(np.cumsum(np.full(10, 0.1)))[:-1], 0.0)  # linear payout to lag 10
    sigma = np.sqrt(np.cumsum(np.full(10, 0.004)[::-1])[::-1])
    alpha = rng.normal(0.0, 0.1, 10)
    mu = np.log(ep)[:, None] + math.log(0.7) + alpha[:, None] + beta[None, :]
    full = np.exp(mu + sigma[None, :] * rng.standard_normal((10, 10)))
    obs = _as_observed(full, ep=1000.0)
    expected_reserve = float(np.sum(np.exp(mu[1:, 9] + 0.5 * sigma[9] ** 2) - full[np.arange(1, 10), 9 - np.arange(1, 10)]))
    p = BayesianCSR(seed=1, **FAST_BAYES).predict(obs)
    assert p.status in (STATUS_OK, STATUS_WARNING)
    lo, hi = np.quantile(p.total_samples, [0.005, 0.995])
    assert lo < expected_reserve < hi
    assert "rhat=" in p.note and "divergent=" in p.note


# ---------------------------------------------------------------- DeepTriangle
def test_deep_triangle_sequences_use_only_upper_cells():
    peers = [_synthetic_observed(s, "ppauto", 200 + s) for s in range(3)]
    seqs = build_sequences(peers, "case")
    assert np.all(np.isfinite(seqs.x)) and np.all(np.isfinite(seqs.y))
    # targets: inside the upper triangle; training targets strictly before the latest diagonal,
    # early-stopping targets exactly on it
    s_per_peer = len(seqs.x) // len(peers)
    a_index = np.concatenate([np.repeat(np.arange(10), [9 - a for a in range(10)])] * len(peers))
    assert len(a_index) == len(seqs.x) and s_per_peer == 45
    for k in range(len(seqs.x)):
        a = a_index[k]
        assert np.all(sp.UPPER_MASK[a][seqs.train_mask[k]]) and np.all(sp.UPPER_MASK[a][seqs.holdout_mask[k]])
        assert np.all(CAL[a][seqs.train_mask[k]] <= 8) and np.all(CAL[a][seqs.holdout_mask[k]] == 9)
        assert not np.any(seqs.train_mask[k] & seqs.holdout_mask[k])


def test_deep_triangle_deterministic_and_records_peers():
    peers = [_synthetic_observed(s, "ppauto", 300 + s) for s in range(4)]
    cfg = DeepTriangleConfig(hidden=8, embed=2, max_epochs=3, patience=2, ensemble=2, n_samples=200)
    target = _synthetic_observed(99, "ppauto", 999)
    preds = []
    for _ in range(2):
        dt = DeepTriangle(cfg, torch.device("cpu"), seed=4).fit(peers)
        preds.append(dt.predict(target))
    assert dt.peer_keys == tuple(sorted(("cas_1988_1997", "ppauto", 300 + s) for s in range(4)))
    np.testing.assert_allclose(preds[0].total_samples, preds[1].total_samples, rtol=1e-6)


# ---------------------------------------------------------------- type barrier and canaries
def _all_baselines():
    prior = BFPrior("ppauto", 0.7, 0.1, 3, (1, 2, 3))
    return [MackChainLadder(n_samples=200, seed=1), OdpBootstrap(n_boot=200, seed=1),
            BornhuetterFerguson({"ppauto": prior}, n_boot=200, seed=1), BayesianCSR(seed=1, **FAST_BAYES)]


def test_baselines_reject_company_records():
    rec = random_record(np.random.default_rng(0))
    for m in _all_baselines():
        with pytest.raises(TypeError):
            m.predict(rec)
    with pytest.raises(TypeError):
        fit_bf_prior([rec], "ppauto")
    with pytest.raises(TypeError):
        DeepTriangle(DeepTriangleConfig(max_epochs=1, ensemble=1), torch.device("cpu")).fit([rec])


@pytest.mark.parametrize("canary", [1e9, -1e9, 0.0])
def test_predictions_do_not_depend_on_the_lower_triangle(canary):
    rec = random_record(np.random.default_rng(5), grcode=7)
    clean, poisoned = sp.observe(rec), sp.observe(with_lower(rec, canary))
    for m in _all_baselines():
        a, b = m.predict(clean), m.predict(poisoned)
        assert a.status in STATUSES
        np.testing.assert_array_equal(a.total_samples, b.total_samples)
        assert a.point == b.point


def test_baseline_modules_never_touch_targets():
    for path in (ROOT / "src" / "baselines").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for name in ("load_targets", "reserve_targets", "CompanyRecord", "ReserveTargets"):
            assert name not in text, f"{path.name} references {name}"


def test_runner_reads_targets_only_in_scoring():
    tree = ast.parse((ROOT / "scripts" / "run_phase1.py").read_text(encoding="utf-8"))
    callers = set()
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "load_targets":
                callers.add(fn.name)
    assert callers == {"score"}


# ---------------------------------------------------------------- metrics
def test_crps_sample_estimator_matches_normal_closed_form():
    rng = np.random.default_rng(0)
    mu, sigma, y = 0.3, 1.7, 1.1
    z = (y - mu) / sigma
    exact = sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi))
    assert crps_from_samples(rng.normal(mu, sigma, 200_000), y) == pytest.approx(exact, rel=0.01)
    assert crps_from_samples(np.full(10, 2.0), 5.0) == pytest.approx(3.0)


def test_company_metrics_normalisation_and_coverage():
    samples = np.linspace(0.0, 200.0, 2001)
    m = company_metrics(point=120.0, samples=samples, y=100.0, ep_total=1000.0)
    assert m["rre"] == pytest.approx(0.02) and m["error"] == pytest.approx(0.02)
    assert m["ape"] == pytest.approx(0.2)
    assert m["cover_75"] == 1.0 and m["cover_99_5"] == 1.0
    assert m["width_95"] == pytest.approx(0.19, rel=1e-3)
    far = company_metrics(point=120.0, samples=samples, y=500.0, ep_total=1000.0)
    assert far["cover_99_5"] == 0.0 and far["pit"] == 1.0


def test_deep_triangle_ignores_lower_triangles_of_peers_and_target():
    recs = [random_record(np.random.default_rng(400 + s), grcode=400 + s) for s in range(4)]
    target = random_record(np.random.default_rng(499), grcode=499)
    cfg = DeepTriangleConfig(hidden=8, embed=2, max_epochs=3, patience=2, ensemble=2, n_samples=200)
    clean = DeepTriangle(cfg, torch.device("cpu"), seed=2).fit([sp.observe(r) for r in recs])
    poisoned = DeepTriangle(cfg, torch.device("cpu"), seed=2).fit([sp.observe(with_lower(r, 1e9)) for r in recs])
    a = clean.predict(sp.observe(target))
    b = poisoned.predict(sp.observe(with_lower(target, -1e9)))
    np.testing.assert_allclose(a.total_samples, b.total_samples, rtol=1e-6)
