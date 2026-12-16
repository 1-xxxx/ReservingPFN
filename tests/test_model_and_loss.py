"""Phase 3 acceptance tests: ReservingPFN model and the bar-distribution loss
(reservingpfn_agents.md §3 Phase 3; docs/phase3_model_design.md)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.data.schedule_p import LOWER_MASK, UPPER_INDEX, UPPER_MASK, CompanyRecord, reserve_targets
from src.model.bar_distribution import BarDistribution, edges_from_samples, tail_scales
from src.model.reserving_pfn import N_QUERIES, QUERY_NAMES, PFNConfig, ReservingPFN, relative_log_ep, targets
from src.prior_engine.features import tokens_from_cumulative
from src.prior_engine.generator import PriorConfig, generate

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/phase3_pfn.yaml").read_text(encoding="utf-8"))
PRIOR_PATH = ROOT / CFG["prior_config"]
PRIOR = PriorConfig.from_dict(yaml.safe_load(PRIOR_PATH.read_text(encoding="utf-8"))["prior"])
BORDERS = ROOT / CFG["borders"]["out"]


def _bar() -> BarDistribution:
    z = np.load(BORDERS)
    return BarDistribution(torch.as_tensor(z["edges"]), torch.as_tensor(z["tail_scale"]))


def _batch(seed: int, b: int):
    return generate(PRIOR, b, torch.Generator().manual_seed(seed))


def _logits(seed: int, shape=(4,), scale: float = 2.0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, N_QUERIES, CFG["borders"]["n_buckets"], generator=g) * scale


# ---- borders ------------------------------------------------------------------------------------


def test_borders_come_from_the_frozen_prior_and_cover_negative_reserves():
    z = np.load(BORDERS)
    assert str(z["prior_sha256"]) == hashlib.sha256(PRIOR_PATH.read_bytes()).hexdigest()
    assert tuple(z["query_names"]) == QUERY_NAMES
    e = z["edges"]
    assert e.shape == (N_QUERIES, CFG["borders"]["n_buckets"] - 1) and e.dtype == np.float32
    assert np.all(np.diff(e, axis=1) > 0)
    h = CFG["borders"]["zero_halfwidth"]
    for q in range(N_QUERIES):
        assert np.sum(e[q] <= -h + 1e-9) - 1 >= CFG["borders"]["min_neg_buckets"]  # rule R6
        assert np.isclose(e[q], -h, atol=1e-7).any() and np.isclose(e[q], h, atol=1e-7).any()


def test_edges_helper_returns_exact_count_and_zero_bucket():
    rng = np.random.default_rng(0)
    y = np.concatenate([rng.lognormal(-2, 1, 50000), np.zeros(20000), -rng.exponential(0.02, 3000)])
    for n_edges in (99, 199):
        e = edges_from_samples(y, n_edges)
        assert len(e) == n_edges and np.all(np.diff(e) > 0)
    y_pos = rng.lognormal(-2, 1, 50000)  # no negative draws at all: negative buckets are still forced
    e = edges_from_samples(y_pos, 199)
    assert np.sum(e <= -5e-4) - 1 >= 5
    sl, sr = tail_scales(y_pos, e)
    assert sl > 0 and sr > 0


# ---- bar distribution ----------------------------------------------------------------------------


def test_density_integrates_to_one():
    bar = _bar()
    logits = _logits(1, (3,))
    p = torch.softmax(logits, -1).double()
    e, s = bar.edges.double(), bar.tail_scale.double()
    # finite buckets: uniform density, so density(midpoint) * width is exact
    mid = 0.5 * (e[:, 1:] + e[:, :-1])
    total = torch.zeros(3, N_QUERIES, dtype=torch.float64)
    for k in range(mid.shape[1]):
        d = bar.log_density(logits, mid[:, k].float().expand(3, -1)).double().exp()
        total += d * (e[:, k + 1] - e[:, k])
    # tails: trapezoid on a fine grid out to 12 tail scales
    for side in (0, 1):
        for q in range(N_QUERIES):
            x0 = float(e[q, 0] if side == 0 else e[q, -1])
            nudge = 1e-5 * max(1.0, abs(x0))  # start just inside the tail: the edge itself belongs to the finite bucket
            xs = torch.linspace(nudge, 12.0 * float(s[q, side]), 20001, dtype=torch.float64)
            pts = (x0 - xs) if side == 0 else (x0 + xs)
            y = torch.zeros(len(pts), N_QUERIES)
            y[:, q] = pts.float()
            lg = logits.unsqueeze(1).expand(3, len(pts), N_QUERIES, -1)
            d = bar.log_density(lg, y.unsqueeze(0).expand(3, -1, -1)).double().exp()[..., q]
            total[:, q] += torch.trapezoid(d, xs, dim=1)
    torch.testing.assert_close(total, torch.ones_like(total), atol=2e-4, rtol=0)
    torch.testing.assert_close(p.sum(-1), torch.ones(3, N_QUERIES, dtype=torch.float64), atol=1e-6, rtol=0)


def test_cdf_quantile_mean_crps_against_monte_carlo():
    bar = _bar()
    logits = _logits(2, (2,), scale=1.5)
    n = 400_000
    x = bar.sample(logits, n, torch.Generator().manual_seed(3)).double()  # (n, 2, Q)
    for lvl in (0.01, 0.25, 0.5, 0.9, 0.995):
        torch.testing.assert_close(bar.cdf(logits, bar.quantile(logits, lvl)), torch.full((2, N_QUERIES), lvl), atol=1e-4, rtol=0)
    mc_sd = x.std(0) / math.sqrt(n)
    assert torch.all((bar.mean(logits).double() - x.mean(0)).abs() <= 5 * mc_sd + 1e-4)
    y = bar.quantile(logits, 0.7) + 0.01
    crps_mc = (x - y.double()).abs().mean(0) - 0.5 * (x[: n // 2] - x[n // 2:]).abs().mean(0)
    torch.testing.assert_close(bar.crps(logits, y).double(), crps_mc, rtol=0.03, atol=2e-4)
    pin = bar.pinball(logits, y, 0.9)
    assert torch.all(pin >= 0)


def test_negative_reserves_have_positive_density():
    bar = _bar()
    logits = _logits(4, (2,))
    for v in (-0.001, -0.05, -1.0, -10.0):
        ld = bar.log_density(logits, torch.full((2, N_QUERIES), v))
        assert torch.isfinite(ld).all()
    assert torch.all(bar.cdf(logits, torch.zeros(2, N_QUERIES)) > 0)
    assert torch.all(bar.quantile(logits, 1e-6) < 0)


def test_crps_of_point_like_distribution_approaches_absolute_error():
    bar = _bar()
    logits = torch.full((1, N_QUERIES, bar.n_buckets), -60.0)
    k = 120
    logits[..., k] = 60.0
    lo, hi = bar.edges[:, k - 1], bar.edges[:, k]
    y = hi + 0.5
    expected = (y - 0.5 * (lo + hi)) - (hi - lo) / 6.0  # uniform on [lo, hi]
    torch.testing.assert_close(bar.crps(logits, y.unsqueeze(0))[0], expected, rtol=1e-4, atol=1e-5)


# ---- model ---------------------------------------------------------------------------------------


def test_parameter_count_and_output_contract():
    main = ReservingPFN(PFNConfig.from_dict(CFG["step3b"]["model"]))
    assert 5_000_000 <= main.n_params() <= 15_000_000
    mvp = ReservingPFN(PFNConfig.from_dict(CFG["step3a"]["model"]))
    b = _batch(5, 8)
    out = mvp(b.tokens, relative_log_ep(b.ep))
    assert out.shape == (8, N_QUERIES, CFG["borders"]["n_buckets"]) and out.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_training_step_has_finite_gradients():
    torch.manual_seed(0)
    model = ReservingPFN(PFNConfig.from_dict(CFG["step3a"]["model"]))
    bar = _bar()
    b = _batch(6, 64)
    y = targets(b.target_r, b.target_r_total)
    nll = bar.nll(model(b.tokens, relative_log_ep(b.ep)), y)
    assert torch.isfinite(nll).all()
    loss = 0.5 * nll[:, -1].mean() + 0.5 * nll[:, :-1].mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_outputs_ignore_the_lower_triangle():
    torch.manual_seed(0)
    model = ReservingPFN(PFNConfig.from_dict(CFG["step3a"]["model"])).eval()
    b = _batch(7, 16)
    low = torch.as_tensor(np.array(LOWER_MASK))
    paid, inc = b.paid_cum.clone(), b.incurred_cum.clone()
    paid[:, low] = 99.0
    inc[:, low] = -99.0
    with torch.no_grad():
        a = model(b.tokens, relative_log_ep(b.ep))
        c = model(tokens_from_cumulative(paid, inc), relative_log_ep(b.ep))
    assert torch.equal(a, c)


def test_context_tokens_never_attend_to_queries():
    model = ReservingPFN(PFNConfig(n_layers=1))
    bias = model._attention_bias(55, N_QUERIES, torch.device("cpu"))
    assert torch.all(bias[:55, 55:] < -1e8) and torch.all(bias[:55, :55] == 0) and torch.all(bias[55:] == 0)


def test_history_switch_is_off_by_default():
    model = ReservingPFN(PFNConfig(n_layers=1))
    b = _batch(8, 2)
    with pytest.raises(ValueError):
        model(b.tokens, relative_log_ep(b.ep), history=torch.zeros(2, 3, 18))
    on = ReservingPFN(PFNConfig(n_layers=1, use_history=True))
    assert on(b.tokens, relative_log_ep(b.ep), history=torch.zeros(2, 3, 18)).shape == (2, N_QUERIES, 200)


def test_relative_premium_is_clipped():
    ep = torch.tensor([[1e-9] + [1e9] * 9, [5.0] * 10])
    r = relative_log_ep(ep)
    assert torch.all(r >= math.log(1e-4) - 1e-5) and torch.all(r <= math.log(1e4) + 1e-5)
    assert torch.allclose(r[1], torch.zeros(10))


def test_targets_match_phase0_definition_of_the_total_reserve_ratio():
    """Training target r_total = sum_i R_i / sum over all 10 AYs of EP_i, the same as Phase 0's
    reserve_targets().reserve_total_lr and Phase 1's true_reserve_lr (requested at the Phase 3 review)."""
    b = _batch(9, 32)
    y = targets(b.target_r, b.target_r_total).double()
    for k in range(32):
        ep = b.ep[k].double().numpy()
        rec = CompanyRecord("synthetic", "none", k, "synthetic", 0, float("nan"), ep,
                            b.paid_cum[k].double().numpy() * ep[:, None],
                            b.incurred_cum[k].double().numpy() * ep[:, None], np.zeros((10, 10)))
        t = reserve_targets(rec)
        assert abs(t.reserve_total_lr - y[k, -1].item()) < 1e-5
        assert abs(t.reserve_total / ep.sum() - y[k, -1].item()) < 1e-5  # Phase 1 true_reserve_lr
        np.testing.assert_allclose(t.reserve_lr[1:], y[k, :-1].numpy(), atol=1e-5)
    assert UPPER_MASK.sum() == 55


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS only on the Mac Studio")
def test_forward_on_mps_matches_cpu_in_float32():
    torch.manual_seed(0)
    model = ReservingPFN(PFNConfig.from_dict(CFG["step3a"]["model"])).eval()
    b = _batch(10, 32)
    with torch.no_grad():
        cpu = model(b.tokens, relative_log_ep(b.ep))
        mps = model.to("mps")(b.tokens.to("mps"), relative_log_ep(b.ep).to("mps"))
    assert mps.dtype == torch.float32
    torch.testing.assert_close(mps.cpu(), cpu, atol=1e-4, rtol=1e-4)


def test_onnx_export_matches_pytorch():
    pytest.importorskip("onnx", reason="onnx is installed at the end of Phase 3 (Jingxi, design review item 5)")
    ort = pytest.importorskip("onnxruntime")
    import tempfile

    torch.manual_seed(0)
    model = ReservingPFN(PFNConfig.from_dict(CFG["step3a"]["model"])).eval()
    b = _batch(11, 4)
    args = (b.tokens, relative_log_ep(b.ep))
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "pfn.onnx"
        torch.onnx.export(model, args, str(path), input_names=["tokens", "rel_log_ep"], output_names=["logits"],
                          dynamic_axes={"tokens": {0: "b"}, "rel_log_ep": {0: "b"}, "logits": {0: "b"}})
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        out = sess.run(None, {"tokens": args[0].numpy(), "rel_log_ep": args[1].numpy()})[0]
    with torch.no_grad():
        ref = model(*args).numpy()
    assert np.max(np.abs(out - ref)) < 1e-4


def test_phase3_evaluation_reads_validation_companies_only():
    import importlib.util

    spec = importlib.util.spec_from_file_location("eval_pfn_validation", ROOT / "scripts/eval_pfn_validation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.allowed_splits() == ("validation",)


def test_step3b_unlock_is_recorded_with_the_approval():
    """3B may only be enabled together with the recorded approval (audit report section 7)."""
    if CFG["step3b"].get("enabled", False):
        text = (ROOT / "reports/phase3a_audit_report.md").read_text(encoding="utf-8")
        assert "## 7. 审核结论" in text


def test_r8_scaled_distribution():
    from src.eval.calibration import ScaledBar, fit_scale

    bar = _bar()
    torch.manual_seed(3)
    logits = torch.randn(3, bar.n_queries, bar.n_buckets)
    y = torch.rand(3, bar.n_queries) * 0.5
    one = ScaledBar(bar, 1.0)
    assert torch.allclose(one.crps(logits, y), bar.crps(logits, y), atol=1e-6)
    assert torch.allclose(one.quantile(logits, 0.9), bar.quantile(logits, 0.9))
    sc = ScaledBar(bar, 2.0)
    m = bar.quantile(logits, 0.5)
    assert torch.allclose(sc.quantile(logits, 0.5), m)
    assert torch.allclose(sc.cdf(logits, sc.quantile(logits, 0.8)), torch.full_like(m, 0.8), atol=2e-3)
    draws = m + 2.0 * (bar.sample(logits, 200_000, torch.Generator().manual_seed(0)) - m)
    mc = (draws - y).abs().mean(0) - 0.5 * (draws[: len(draws) // 2] - draws[len(draws) // 2:]).abs().mean(0)
    assert torch.allclose(sc.crps(logits, y), mc, atol=5e-3)
    s, scores = fit_scale(bar, logits, y[:, -1].numpy())
    assert scores.min() == scores[np.argmin(scores)] and 0.5 <= s <= 5.0


def test_significance_helpers():
    from src.eval.significance import diebold_mariano, holm, wilcoxon_p

    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 1.0, 400)
    b = a - 0.3 + rng.normal(0, 0.1, 400)
    z, p = diebold_mariano(a, b)
    assert z > 0 and p < 1e-6 and wilcoxon_p(a, b) < 1e-6
    z0, p0 = diebold_mariano(a, a + rng.normal(0, 0.1, 400))
    assert p0 > 0.001
    assert np.allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


def test_cold_start_mask_matches_main_model_and_hides_old_years():
    from src.model.reserving_pfn import mask_tokens

    torch.manual_seed(0)
    model = ReservingPFN(PFNConfig.from_dict(CFG["step3a"]["model"])).eval()
    b = _batch(5, 3)
    rel = relative_log_ep(b.ep)
    full = torch.ones(3, 10, dtype=torch.bool)
    assert torch.equal(relative_log_ep(b.ep, full), rel)
    with torch.no_grad():
        assert torch.allclose(model(b.tokens, rel), model(b.tokens, rel, ay_mask=full), atol=1e-6)
        m = torch.arange(10)[None, :] >= 5  # keep the latest 5 accident years
        m = m.expand(3, -1)
        tok = mask_tokens(b.tokens, m)
        rel_m = relative_log_ep(b.ep, m)
        out = model(tok, rel_m, ay_mask=m)
        noisy = tok.clone()
        ay = torch.as_tensor(UPPER_INDEX[:, 0])
        noisy[:, ay < 5, 3:] += 5.0  # change the hidden accident years only
        assert torch.allclose(out, model(noisy, rel_m, ay_mask=m), atol=1e-5)
        assert torch.isfinite(out).all() and (rel_m[:, :5] == 0).all()
