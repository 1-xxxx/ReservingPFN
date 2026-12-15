"""Phase 2 acceptance tests for the prior engine (reservingpfn_agents.md §3 Phase 2)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.data.schedule_p import LOWER_MASK, UPPER_MASK, ObservedTriangle, extract_features
from src.prior_engine.features import tokens_from_cumulative
from src.prior_engine.generator import FLAG_NAMES, PriorConfig, generate, pattern_cdf, pattern_parameters
from src.prior_engine.ppc import cell_stats, load_real, mask_upper, summary_frame

ROOT = Path(__file__).resolve().parents[1]
CFG_ALL = yaml.safe_load((ROOT / "configs/phase2_prior.yaml").read_text(encoding="utf-8"))
CFG = PriorConfig.from_dict(CFG_ALL["prior"])


def _gen(seed: int = 0, b: int = 512, cfg: PriorConfig = CFG):
    return generate(cfg, b, torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("b", [256, 1024])
def test_shapes_dtypes_finite(b):
    out = _gen(1, b)
    assert out.paid_cum.shape == (b, 10, 10) and out.incurred_cum.shape == (b, 10, 10)
    assert out.ep.shape == (b, 10) and out.tokens.shape == (b, 55, 8)
    assert out.target_r.shape == (b, 10) and out.target_r_total.shape == (b,)
    for t in (out.paid_cum, out.incurred_cum, out.ep, out.tokens, out.target_r, out.target_r_total,
              *out.params.values()):
        assert t.dtype == torch.float32
        assert torch.isfinite(t).all()
    assert set(out.flags) == set(FLAG_NAMES)
    assert (out.ep > 0).all()


def test_deterministic_per_seed():
    a, b, c = _gen(7), _gen(7), _gen(8)
    assert torch.equal(a.paid_cum, b.paid_cum) and torch.equal(a.incurred_cum, b.incurred_cum)
    assert torch.equal(a.tokens, b.tokens)
    assert not torch.equal(a.paid_cum, c.paid_cum)


def test_tokens_match_phase0_feature_extraction():
    """The generator's tokens equal extract_features on the same triangle wrapped as an
    ObservedTriangle (amounts in USD, lower triangle NaN, bulk = 0 so case incurred = incurred)."""
    out = _gen(3, 64)
    for k in range(64):
        ep = out.ep[k].double().numpy()
        paid = out.paid_cum[k].double().numpy() * ep[:, None]
        inc = out.incurred_cum[k].double().numpy() * ep[:, None]
        nan_low = lambda a: np.where(UPPER_MASK, a, np.nan)  # noqa: E731
        obs = ObservedTriangle("synthetic", "none", k, ep, nan_low(paid), nan_low(inc), nan_low(np.zeros_like(paid)))
        np.testing.assert_allclose(out.tokens[k].numpy(), extract_features(obs), rtol=2e-5, atol=2e-6)


def test_tokens_ignore_lower_triangle():
    out = _gen(4, 32)
    low = torch.as_tensor(LOWER_MASK)
    paid = out.paid_cum.clone()
    inc = out.incurred_cum.clone()
    paid[:, low] = 1e9
    inc[:, low] = -1e9
    assert torch.equal(tokens_from_cumulative(paid, inc), out.tokens)


def test_targets_are_lower_triangle_paid():
    out = _gen(5, 128)
    p = out.paid_cum
    for i in range(10):
        expect = p[:, i, 9] - p[:, i, 9 - i]
        torch.testing.assert_close(out.target_r[:, i], expect)
    assert torch.all(out.target_r[:, 0] == 0)
    total = (out.target_r * out.ep).sum(1) / out.ep.sum(1)
    torch.testing.assert_close(out.target_r_total, total)


@pytest.mark.parametrize("family", [0, 1, 2])
def test_pattern_anchors_and_monotonicity(family):
    n = 200
    p10 = torch.linspace(0.6, 0.995, n)
    p1 = 0.05 + 0.4 * torch.rand(n, generator=torch.Generator().manual_seed(family))
    p1 = torch.minimum(p1, p10 - 0.05)
    fam = torch.full((n,), family)
    theta, omega = pattern_parameters(fam, p1, p10)
    t = torch.arange(0, 11, dtype=torch.float32).view(1, -1)
    g = pattern_cdf(fam.view(-1, 1), theta.view(-1, 1), omega.view(-1, 1), t)
    torch.testing.assert_close(g[:, 1], p1, rtol=1e-4, atol=1e-5)
    if family != 0:  # the exponential family has one parameter: G(10) follows from G(1)
        torch.testing.assert_close(g[:, 10], p10, rtol=1e-4, atol=1e-5)
    assert torch.all(g[:, 0] == 0) and torch.all(torch.diff(g, dim=1) >= 0) and torch.all(g <= 1)


def test_without_recoveries_and_artefacts_paid_never_decreases():
    cfg = CFG.mechanism_off("recovery", "artefact")
    out = _gen(6, 1024, cfg)
    assert torch.all(torch.diff(out.paid_cum, dim=2) >= -1e-6)
    assert not out.flags["recovery"].any() and not out.flags["artefact"].any()


def test_pure_odp_ablation_switches_mechanisms_off():
    cfg = CFG.mechanism_off("settlement_change", "inflation", "regime", "recovery", "heavy", "artefact")
    out = _gen(9, 512, cfg)
    for name in ("settlement_change", "inflation", "regime", "recovery", "heavy", "ay_cat", "cal_shock", "artefact"):
        assert not out.flags[name].any(), name
    assert torch.all(out.params["infl_mean"] == 0) and torch.all(out.params["kappa"] == 0)


def test_mechanism_frequencies_follow_config():
    out = _gen(10, 8192)
    expect = {"settlement_change": CFG.settlement_change_prob, "inflation": CFG.inflation_prob,
              "regime": CFG.regime_prob, "recovery": CFG.recovery_prob, "heavy": CFG.heavy_prob,
              "no_case": CFG.no_case_prob, "artefact": CFG.artefact_prob}
    for k, p in expect.items():
        assert abs(out.flags[k].float().mean().item() - p) < 0.025, k


def test_mechanisms_produce_negative_increments():
    out = _gen(11, 2048)
    up = torch.as_tensor(UPPER_MASK)[:, 1:]
    d_paid = torch.diff(out.paid_cum, dim=2)[:, up]
    d_inc = torch.diff(out.incurred_cum, dim=2)[:, up]
    assert 0.0 < (d_paid < 0).float().mean() < 0.2
    assert 0.05 < (d_inc < 0).float().mean() < 0.6


def test_throughput_at_least_2000_per_second():
    gen = torch.Generator().manual_seed(12)
    generate(CFG, 1024, gen)  # warm-up
    t0 = time.perf_counter()
    n = 0
    for _ in range(5):
        n += len(generate(CFG, 1024, gen))
    rate = n / (time.perf_counter() - t0)
    assert rate >= 2000, f"{rate:.0f} triangles/sec"


def test_config_rejects_unknown_or_missing_keys():
    d = dict(CFG_ALL["prior"])
    with pytest.raises(ValueError):
        PriorConfig.from_dict({**d, "typo_key": 1})
    d.pop("heavy_prob")
    with pytest.raises(ValueError):
        PriorConfig.from_dict(d)


# ---- PPC: upper triangle only, validation companies during design ----------------------------


def test_ppc_statistics_refuse_lower_triangle():
    out = _gen(13, 16)
    paid, inc = out.paid_cum.double().numpy(), out.incurred_cum.double().numpy()
    with pytest.raises(ValueError):
        cell_stats(paid, inc)
    s = summary_frame(mask_upper(paid), mask_upper(inc))
    assert len(s) == 16


def test_ppc_design_mode_reads_validation_companies_only():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_phase2_ppc", ROOT / "scripts/run_phase2_ppc.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.real_splits(final=False) == ("validation",)
    assert mod.real_splits(final=True) == ("validation", "test")
    from src.data.pipeline import Phase0Config

    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    processed = p0.processed_dir
    if not processed.exists():
        pytest.skip("processed data not built")
    paid, inc, meta = load_real(processed, ("validation",))
    assert set(meta["split"]) == {"validation"}
    assert np.isnan(paid[:, ~UPPER_MASK]).all() and np.isnan(inc[:, ~UPPER_MASK]).all()
