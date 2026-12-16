"""Diagnostic refit of the A2 correlated chain ladder with the monograph prior (docs/paper_benchmarks_plan.md §7).

A descriptive diagnostic of CCL alone, after the CCL check (reports/paper_benchmarks/ccl_check.md): does the
miscalibration on Meyers' terms come from the registered fallback (hierarchical) level prior? It does not replace or
rescore the A2 results and makes no comparison with ReservingPFN or any other method.

Modes
  --fit      fits Meyers' 200 triangles (1988-1997, four lines x 50) with prior="monograph" and the settings of the
             official A2 run; saves the draws (reports/paper_benchmarks/a2_ccl_diag_meyers200.npz/.json, SHA-256)
             before any target is read and refuses to overwrite.
  --sampler  commercial auto 353 only, same prior: (ii) the official settings with another seed, (iii) 4 chains x
             (2,000 + 5,000), target acceptance 0.99, (iv) non-centred levels alpha_w = log EP_w + logelr + sqrt(10)
             eta_w, eta_w ~ N(0, 1); saves reports/paper_benchmarks/a2_ccl_diag_353.npz/.json. Variant (i) is the
             triangle's fit in --fit.
  --score    Meyers' calibration (percentile of case incurred at lag 10, K-S, coverage) next to Meyers (2015, 2019)
             and the official hierarchical-prior predictions on the same triangles; insurer 353; reproduction of the
             validation-only monograph run on the 30 validation triangles; convergence; the registered verdict.
             Writes reports/paper_benchmarks/ccl_diag_*.csv and ccl_diag_pp.png.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import expit  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.baselines.ccl as ccl_mod  # noqa: E402
from scripts.paper_benchmarks_common import KEY, OUT, load, load_checked, processed_dir, read_config, save_once  # noqa: E402
from scripts.run_paper_a2_ccl import fit_all, pack  # noqa: E402
from scripts.run_paper_a2_ccl_check import (  # noqa: E402
    FOUR, ILLUSTRATIVE, MEYERS, OLD, chain_ladder_u, finite, ks_row, percentiles, truth)
from src.baselines.ccl import (  # noqa: E402
    I_A, I_ALPHA, I_BETA, I_LOGELR, I_RHO, LOGELR_HI, LOGELR_LO, N, CCLModel, CorrelatedChainLadder, _log_jac)
from src.data.pipeline import load_targets  # noqa: E402

PRED = OUT / "a2_ccl_diag_meyers200.npz"
PRED353 = OUT / "a2_ccl_diag_353.npz"
VAL_MONO = OUT / "a2_ccl_validation_monograph.npz"
RUN = ROOT / "runs/paper_a2_ccl_diag"
SEED_ALT = 20261290
SQ10 = math.sqrt(10.0)
# registered verdict (plan §7)
D_ALL_MAX = 12.0
D_LINE_MAX = {"comauto": 19.2, "ppauto": 19.2, "wkcomp": 19.2, "othliab": 20.8}
SD353, SD353_TOL = 1901.0, 0.15


class CCLModelNonCentred(CCLModel):
    """The monograph prior with non-centred levels: alpha_w = log EP_w + logelr + sqrt(10) eta_w, eta_w ~ N(0, 1)."""

    def __init__(self, obs, prior: str = "monograph"):
        super().__init__(obs, "monograph")

    def constrained(self, q: np.ndarray):
        logelr, _, beta, sigma2, rho = super().constrained(q)
        q = np.atleast_2d(q)
        return logelr, self.log_ep[None] + logelr[:, None] + SQ10 * q[:, I_ALPHA], beta, sigma2, rho

    def logp_grad(self, q: np.ndarray) -> tuple[float, np.ndarray]:
        u0 = q[I_LOGELR]
        s0 = expit(u0)
        logelr = LOGELR_LO + (LOGELR_HI - LOGELR_LO) * s0
        eta = q[I_ALPHA]
        alpha = self.log_ep + logelr + SQ10 * eta
        uv = q[I_BETA.start:I_A.stop]
        suv = expit(uv)
        beta = np.append(-5.0 + 10.0 * suv[: N - 1], 0.0)
        sigma2 = np.cumsum(suv[N - 1:][::-1])[::-1]
        sr = expit(q[I_RHO])
        rho = -1.0 + 2.0 * sr
        ll, g_mu, g_s2, g_rho = self.loglik(alpha, beta, sigma2, rho)
        g_alpha = g_mu.sum(axis=1)
        grad = np.empty(self.dim)
        lp = -0.5 * float(eta @ eta)
        grad[I_ALPHA] = SQ10 * g_alpha - eta
        grad[I_LOGELR] = float(g_alpha.sum()) * (LOGELR_HI - LOGELR_LO) * s0 * (1.0 - s0) + (1.0 - 2.0 * s0)
        dsig = suv * (1.0 - suv)
        grad[I_BETA.start:I_A.stop] = np.concatenate([g_mu.sum(axis=0)[: N - 1] * 10.0, np.cumsum(g_s2)]) * dsig \
            + (1.0 - 2.0 * suv)
        grad[I_RHO] = g_rho * 2.0 * sr * (1.0 - sr) + (1.0 - 2.0 * sr)
        out = ll + lp + _log_jac(np.array([u0, q[I_RHO]])) + _log_jac(uv)
        if not (math.isfinite(out) and np.all(np.isfinite(grad))):
            return -math.inf, np.zeros(self.dim)
        return out, grad

    def initial_point(self) -> np.ndarray:
        z = super().initial_point()
        logelr = LOGELR_LO + (LOGELR_HI - LOGELR_LO) * expit(z[I_LOGELR])
        z[I_ALPHA] = (z[I_ALPHA] - self.log_ep - logelr) / SQ10
        return z


def meyers_index(meta: pd.DataFrame) -> np.ndarray:
    m = ((meta.vintage == OLD) & meta.line.isin(FOUR)).to_numpy() & np.array([int(g) in MEYERS.get(ln, []) for ln, g in zip(meta.line, meta.grcode)])
    idx = np.where(m)[0]
    assert len(idx) == 200 and all((meta.line.iloc[idx] == ln).sum() == 50 for ln in FOUR)
    return idx


def index_353(meta: pd.DataFrame) -> int:
    return int(np.where((meta.vintage == OLD) & (meta.line == "comauto") & (meta.grcode == 353))[0][0])


VARIANTS = {"ii_other_seed": {"seed": SEED_ALT},
            "iii_long_ta099": {"n_warmup": 2000, "n_draws": 5000, "target_accept": 0.99},
            "iv_non_centred": {}}


def _variant(args):
    name, kw, o = args
    if name == "iv_non_centred":
        ccl_mod.CCLModel = CCLModelNonCentred  # this worker process only; fit() builds its model from this name
    t0 = time.time()
    r = CorrelatedChainLadder(**kw).fit(o)
    r["wall_seconds"] = time.time() - t0
    return name, r


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fit", action="store_true")
    g.add_argument("--sampler", action="store_true")
    g.add_argument("--score", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    obs, meta = load()
    meta = meta.reset_index(drop=True)
    cfg = read_config()["ccl"]
    settings = dict(cfg["settings"])
    code_sha = hashlib.sha256(Path(ccl_mod.__file__).read_bytes()).hexdigest()

    if args.fit:
        idx = meyers_index(meta)
        kw = dict(settings, prior="monograph")
        t0 = time.time()
        res = fit_all([obs[k] for k in idx], kw, args.workers, RUN / "progress.txt")
        z = pack(res, meta.iloc[idx].reset_index(drop=True))
        info = save_once(PRED, {"method": "CCL diagnostic refit, monograph prior, Meyers' 200 triangles (plan §7)",
                                "prior": "monograph", "settings": kw, "n": len(idx),
                                "n_test": int((meta.split.iloc[idx] == "test").sum()),
                                "minutes": (time.time() - t0) / 60, "workers": args.workers,
                                "machine": platform.platform(), "numpy": np.__version__, "code_sha256": code_sha},
                         **z)
        print("saved before reading targets:", info["predictions_sha256"], f"{info['minutes']:.1f} min")
        return

    k353 = index_353(meta)
    if args.sampler:
        o = obs[k353]
        jobs = [(name, dict(settings, prior="monograph", **extra), o) for name, extra in VARIANTS.items()]
        t0 = time.time()
        with mp.get_context("spawn").Pool(len(jobs)) as pool:
            res = dict(pool.map(_variant, jobs))
        arrays = {}
        for name, r in res.items():
            arrays[f"{name}_u_lr"] = r["u_lr"]
            for f in ("rhat", "ess", "n_divergent", "n_max_depth", "seconds", "wall_seconds"):
                arrays[f"{name}_{f}"] = np.array(r[f])
            arrays[f"{name}_status"] = np.array(r["status"])
            arrays[f"{name}_note"] = np.array(r["note"])
        info = save_once(PRED353, {"method": "CCL sampler check on commercial auto 353, monograph prior (plan §7)",
                                   "variants": {n: dict(settings, prior="monograph", **e) for n, e in VARIANTS.items()},
                                   "minutes": (time.time() - t0) / 60, "machine": platform.platform(),
                                   "numpy": np.__version__, "code_sha256": code_sha}, **arrays)
        print("saved:", info["predictions_sha256"])
        for name, r in res.items():
            print(name, r["status"], r["note"][:160])
        return

    # ------------------------------------------------------------------ score
    idx = meyers_index(meta)
    zd, info = load_checked(PRED)
    key = pd.DataFrame({"vintage": zd["vintage"], "line": zd["line"], "grcode": zd["grcode"].astype(int)})
    assert key.equals(meta.iloc[idx][KEY].astype({"grcode": int}).reset_index(drop=True))
    zh, _ = load_checked(OUT / "a2_ccl_predictions.npz")
    t = truth(meta)
    base = meta.iloc[idx][KEY + ["split", "ep_total"]].reset_index(drop=True)
    u_true = t.u_true.to_numpy()[idx]

    rows, pcs = [], {}
    for name, u, status in [("monograph prior (diagnostic refit)", zd["u_lr"], zd["status"]),
                            ("hierarchical prior (official A2)", zh["u_lr"][idx], zh["status"][idx])]:
        ok = (status != "failed") & np.isfinite(u_true)
        pc = pd.concat([base[ok].reset_index(drop=True), percentiles(u[ok], u_true[ok])], axis=1)
        pc["status"] = status[ok]
        pc["n_nonfinite"] = (~np.isfinite(u[ok])).sum(axis=1)
        pcs[name] = pc
        for sub, d in [("meyers_200", pc), ("meyers_200 test", pc[pc.split == "test"]),
                       ("meyers_200 validation", pc[pc.split == "validation"])]:
            for ln in FOUR:
                rows.append({"predictions": name, **ks_row(d[d.line == ln], sub, ln)})
            rows.append({"predictions": name, **ks_row(d, sub, "all four"),
                         "n_failed": int((status == "failed").sum()) if sub == "meyers_200" else np.nan})
    cal = pd.DataFrame(rows)
    cal.to_csv(OUT / "ccl_diag_calibration.csv", index=False)
    pd.concat([p.assign(predictions=n) for n, p in pcs.items()]).to_csv(OUT / "ccl_diag_percentiles.csv", index=False)

    # width and location: monograph refit against the official hierarchical predictions, and the chain ladder
    fm, fh = finite(zd["u_lr"]), finite(zh["u_lr"][idx])
    both = (zd["status"] != "failed") & (zh["status"][idx] != "failed")
    q = lambda x, p: np.nanquantile(x, p, axis=1)  # noqa: E731
    sdlog = lambda x: np.nanstd(np.log(np.where(x > 0, x, np.nan)), axis=1)  # noqa: E731
    cl_u = np.array([chain_ladder_u(obs[k]) for k in idx]) / base.ep_total.to_numpy()
    wl = base.assign(iqr_ratio=(q(fm, .75) - q(fm, .25)) / (q(fh, .75) - q(fh, .25)), sdlog_ratio=sdlog(fm) / sdlog(fh),
                     median_ratio=np.nanmedian(fm, axis=1) / np.nanmedian(fh, axis=1),
                     med_mono=np.nanmedian(fm, axis=1), med_hier=np.nanmedian(fh, axis=1), cl_u=cl_u, u_true=u_true)[both]
    wrows = []
    for name, g_ in [("all four", wl), *[(ln, wl[wl.line == ln]) for ln in FOUR]]:
        pos = g_[(g_.cl_u > 0) & (g_.u_true > 0) & (g_.med_mono > 0) & (g_.med_hier > 0)]
        wrows.append({"subset": name, "n": len(g_), "iqr_ratio_median": g_.iqr_ratio.median(),
                      "sdlog_ratio_median": g_.sdlog_ratio.median(), "median_ratio_median": g_.median_ratio.median(),
                      "median_log_mono_median_over_cl": float(np.median(np.log(pos.med_mono / pos.cl_u))),
                      "median_log_hier_median_over_cl": float(np.median(np.log(pos.med_hier / pos.cl_u))),
                      "share_outcome_below_mono_median": float(np.mean(pos.u_true < pos.med_mono)),
                      "share_outcome_below_hier_median": float(np.mean(pos.u_true < pos.med_hier))})
    pd.DataFrame(wrows).to_csv(OUT / "ccl_diag_width_location.csv", index=False)

    # reproduction: the 30 validation triangles against the validation-only monograph run (same code, seed, settings)
    zv = np.load(VAL_MONO, allow_pickle=False)
    kv = pd.DataFrame({"vintage": zv["vintage"], "line": zv["line"], "grcode": zv["grcode"].astype(int)})
    m = key.reset_index().merge(kv.reset_index(), on=KEY, suffixes=("_d", "_v"))
    a, b = zd["u_lr"][m.index_d.to_numpy()], zv["u_lr"][m.index_v.to_numpy()]
    rep = {"n": len(m), "bitwise_equal": int(sum(np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b))),
           "max_abs_diff": float(np.nanmax(np.abs(a.astype(np.float64) - b))) if len(m) else np.nan}

    # insurer 353: variants (i)-(iv), the official hierarchical predictions, Meyers' tables
    t353 = load_targets(processed_dir(), OLD, "comauto")
    n353 = list(t353["grcode"]).index(353)
    o = obs[k353]
    c1 = float(o.incurred_total[0, 9] - o.bulk[0, 9])
    ep = float(meta.at[k353, "ep_total"])
    outcome = c1 + float(np.sum(t353["incurred_total_lower"][n353][1:, 9] - t353["bulk_lower"][n353][1:, 9]))
    i353 = int(np.where(key.grcode.eq(353) & key.line.eq("comauto"))[0][0])
    z3, info3 = load_checked(PRED353) if PRED353.exists() else ({}, {})

    def row(model: str, u: np.ndarray, rhat=np.nan, ndiv=np.nan, sec=np.nan, status="") -> dict:
        tot = finite(u) * ep + c1
        tot = tot[np.isfinite(tot)]
        return {"model": model, "mean": float(tot.mean()), "sd": float(tot.std()), "outcome": outcome,
                "percentile": float(100.0 * np.mean(tot <= outcome)), "n_draws": len(tot), "rhat": float(rhat),
                "n_divergent": float(ndiv), "seconds": float(sec), "status": status}

    ill = [row("(i) monograph prior, official settings", zd["u_lr"][i353], zd["rhat"][i353], zd["n_divergent"][i353],
               zd["seconds"][i353], str(zd["status"][i353]))]
    for name in VARIANTS:
        if f"{name}_u_lr" in z3:
            ill.append(row({"ii_other_seed": "(ii) monograph prior, other seed",
                            "iii_long_ta099": "(iii) monograph prior, 4 x (2,000 + 5,000), target 0.99",
                            "iv_non_centred": "(iv) monograph prior, non-centred levels"}[name],
                           z3[f"{name}_u_lr"], z3[f"{name}_rhat"], z3[f"{name}_n_divergent"], z3[f"{name}_seconds"],
                           str(z3[f"{name}_status"])))
    ill.append(row("hierarchical prior (official A2)", zh["u_lr"][k353], zh["rhat"][k353], zh["n_divergent"][k353],
                   zh["seconds"][k353], str(zh["status"][k353])))
    ill += [{"model": mm, "mean": mu, "sd": sd, "outcome": 40061.0, "percentile": p} for mm, mu, sd, p in ILLUSTRATIVE]
    ill = pd.DataFrame(ill)
    ill.to_csv(OUT / "ccl_diag_353.csv", index=False)

    # convergence of the refit and of the official predictions on the same triangles, by line
    conv = []
    for pname, zz, ii in [("monograph prior (diagnostic refit)", zd, np.arange(len(idx))),
                          ("hierarchical prior (official A2)", zh, idx)]:
        c = base.assign(status=zz["status"][ii], div_frac=zz["n_divergent"][ii] / zz["u_lr"].shape[1],
                        rhat=zz["rhat"][ii], seconds=zz["seconds"][ii],
                        nonfinite=(~np.isfinite(zz["u_lr"][ii])).sum(axis=1))
        for name, g_ in [("all four", c), *[(ln, c[c.line == ln]) for ln in FOUR]]:
            ok_ = g_[g_.status != "failed"]
            conv.append({"predictions": pname, "subset": name, "n": len(g_),
                         "failed": int((g_.status == "failed").sum()),
                         "warning": int((g_.status == "warning").sum()), "div_frac_median": ok_.div_frac.median(),
                         "share_div_gt_1pct": float(np.mean(ok_.div_frac > 0.01)),
                         "share_div_gt_5pct": float(np.mean(ok_.div_frac > 0.05)),
                         "n_rhat_gt_105": int((ok_.rhat > 1.05).sum()), "rhat_max": ok_.rhat.max(),
                         "triangles_with_nonfinite_draws": int((ok_.nonfinite > 0).sum()),
                         "seconds_median": ok_.seconds.median(), "seconds_total": float(g_.seconds.sum())})
    conv = pd.DataFrame(conv)
    conv.to_csv(OUT / "ccl_diag_convergence.csv", index=False)

    # registered verdict (plan §7)
    mono = cal[(cal.predictions.str.startswith("monograph")) & (cal.subset == "meyers_200")].set_index("line")
    sd_i = float(ill.iloc[0].sd)
    checks = {"D all four <= 12.0": bool(mono.at["all four", "meyers_D"] <= D_ALL_MAX),
              **{f"D {ln} <= {D_LINE_MAX[ln]}": bool(mono.at[ln, "meyers_D"] <= D_LINE_MAX[ln]) for ln in FOUR},
              "SD 353 within 15% of 1,901": bool(abs(sd_i / SD353 - 1.0) <= SD353_TOL)}
    verdict = ("implementation correct, the gap comes from the fallback prior" if all(checks.values())
               else "still inconsistent")
    sens = {r.model: float(r.sd / sd_i - 1.0) for r in ill.iloc[1:4].itertuples() if r.model.startswith("(")}
    pd.DataFrame([{"criterion": k, "met": v} for k, v in checks.items()] +
                 [{"criterion": "verdict", "met": verdict}] +
                 [{"criterion": f"SD 353 change vs (i): {k}", "met": f"{v:+.3f}"} for k, v in sens.items()] +
                 [{"criterion": "validation triangles reproduced bitwise", "met": f"{rep['bitwise_equal']}/{rep['n']}"},
                  {"criterion": "max abs difference to the validation-only run", "met": f"{rep['max_abs_diff']:.3g}"},
                  {"criterion": "refit minutes (12 processes)", "met": f"{info['minutes']:.1f}"}]
                 ).to_csv(OUT / "ccl_diag_verdict.csv", index=False)

    # p-p plots: monograph refit (top) and official hierarchical predictions (bottom), Meyers' 200
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 5, figsize=(16, 6.8))
    for r_, (name, pc) in enumerate(pcs.items()):
        for a_, (ln, g_) in zip(ax[r_], [*[(ln, pc[pc.line == ln]) for ln in FOUR], ("all four", pc)]):
            p = np.sort(g_.percentile.to_numpy())
            n = len(p)
            e = 100.0 * np.arange(1, n + 1) / (n + 1)
            crit = 136.0 / np.sqrt(n)
            a_.plot(e, p, ".", ms=3)
            a_.plot([0, 100], [0, 100], "k-", lw=0.8)
            a_.plot([0, 100], [crit, 100 + crit], "k--", lw=0.6)
            a_.plot([0, 100], [-crit, 100 - crit], "k--", lw=0.6)
            dd = cal[(cal.predictions == name) & (cal.subset == "meyers_200") & (cal.line == ln)].iloc[0].meyers_D
            a_.set_title(f"{name.split(' (')[0]}, {ln}: n = {n}, D = {dd:.1f} (crit. {crit:.1f})", fontsize=7)
            a_.set_xlim(0, 100)
            a_.set_ylim(0, 100)
            a_.set_xlabel("Expected", fontsize=8)
        ax[r_][0].set_ylabel("Predicted percentile", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "ccl_diag_pp.png", dpi=150)

    pd.set_option("display.width", 250)
    print(cal.round(4).to_string(index=False))
    print(pd.DataFrame(wrows).round(4).to_string(index=False))
    print(ill.round(2).to_string(index=False))
    print(conv.round(4).to_string(index=False))
    print("reproduction of the validation-only run:", rep)
    print("checks:", checks)
    print("verdict:", verdict, "| SD 353 changes vs (i):", {k: round(v, 3) for k, v in sens.items()})


if __name__ == "__main__":
    main()
