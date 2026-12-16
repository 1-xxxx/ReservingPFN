"""Cold-start BF comparator: sensitivity to development-factor risk and process risk, and the extension model's
mean CRPS relative to BF with company-cluster intervals (post hoc, second-round review of 2026-12-16).

The committed cold-start BF (scripts/run_phase4_coldstart.py) has ELR uncertainty only: reserve = ELR x sum of
retained premium x (1 - 1/CDF), CDF from the company's own retained rows where they can estimate a factor and from
validation peers otherwise, ELR lognormal around the peers' median chain-ladder ELR. Variants here (test triangles,
every k of the curve; all inputs are the company's retained rows and validation peers, as before):
- bf_peer_pattern: development pattern from validation peers only (no own factors); ELR uncertainty only.
- bf_param: committed point; draws add parameter risk of the development pattern and of the ELR median: each draw
  resamples the validation peers (companies, with replacement; one set of 4000 resamples per vintage and line) for the
  peer factors and the ELR median, and the company's retained accident years (with replacement) for its own factors
  (peer factor where the resampled rows cannot estimate one).
- bf_param_process: bf_param plus process risk: gamma with mean R and variance phi |R| (sign-mirrored for R < 0),
  phi = median over validation peers of (ODP Pearson phi / mean annual premium), times the mean retained premium.
Outputs reports/phase4/coldstart_bf_sensitivity.csv (per k and variant, with the change in mean CRPS relative to
the pre-specified BF), coldstart_vs_bf.csv (extension model minus BF, both weightings, cluster bootstrap),
coldstart_bf_sensitivity_crps.csv (per-triangle CRPS of every method, input of
scripts/run_phase4_coldstart_bootstrap_mc.py) and coldstart_bf_sensitivity.md.

Third-round review: the extension model against the pre-specified BF ("bf") is the same comparison as in the cold-start
significance tables (coldstart_significance.csv for k = 4, 5, coldstart_curve_significance.csv for the other k).
Those rows of coldstart_vs_bf.csv now quote the intervals of the significance tables (column boot_source) instead
of drawing their own, so one comparison has one interval. The draws are still made in the old order, so the rows of
the other BF variants keep their random numbers.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_pfn_validation import md_table  # noqa: E402
from scripts.run_phase4_cluster_bootstrap import boot  # noqa: E402
from scripts.run_phase4_coldstart import LATEST, N, comparator_points, retained_target, validation_peers  # noqa: E402
from scripts.run_phase4_test import load_all  # noqa: E402
from src.baselines.bf import company_cl_elr, fit_bf_prior  # noqa: E402
from src.baselines.odp_bootstrap import odp_setup, process_draw  # noqa: E402
from src.data.pipeline import Phase0Config, load_targets  # noqa: E402
from src.eval.metrics import company_metrics  # noqa: E402

OUT = ROOT / "reports/phase4"
KEY = ["vintage", "line", "grcode", "k"]
S = 4000
SEED_DRAW, SEED_BOOT = 20261273, 20261274


def peer_stats(peers: list) -> dict:
    num, den = np.zeros((len(peers), N - 1)), np.zeros((len(peers), N - 1))
    for p_i, p in enumerate(peers):
        c = np.asarray(p.paid_cum, float)
        for j in range(N - 1):
            ok = np.isfinite(c[:, j]) & np.isfinite(c[:, j + 1])
            num[p_i, j], den[p_i, j] = c[ok, j + 1].sum(), c[ok, j].sum()
    elr = np.array([company_cl_elr(p) for p in peers])
    phis = []
    for p in peers:
        st = odp_setup(np.asarray(p.paid_cum, float))
        if not st.failed:
            phis.append(st.phi / float(np.mean(p.ep_net)))
    return {"num": num, "den": den, "elr": elr, "phi_rel": float(np.median(phis)), "n_phi": len(phis)}


def peer_draws(ps: dict, rng) -> tuple[np.ndarray, np.ndarray]:
    """(S, 9) peer factors and (S,) ELR medians from company resamples of the validation peers."""
    p = len(ps["elr"])
    w = rng.multinomial(p, np.full(p, 1.0 / p), size=S).astype(float)
    nb, db = w @ ps["num"], w @ ps["den"]
    pf = np.where(db > 0, nb / np.where(db > 0, db, 1.0), 1.0)
    good = np.isfinite(ps["elr"]) & (ps["elr"] > 0)
    elr = np.empty(S)
    for s in range(S):
        x = np.repeat(ps["elr"][good], w[s, good].astype(int))
        elr[s] = np.median(x) if x.size else np.median(ps["elr"][good])
    return pf, elr


def own_factor_draws(cum: np.ndarray, k: int, pf_draw: np.ndarray, rng) -> np.ndarray:
    """(S, 9) factors: own retained rows resampled with replacement where they can estimate a factor, else peer."""
    rows = np.arange(N - k, N)
    cnt = rng.multinomial(k, np.full(k, 1.0 / k), size=S).astype(float)
    f = pf_draw.copy()
    for j in range(N - 1):
        el = (rows <= N - 2 - j) & np.isfinite(cum[rows, j]) & np.isfinite(cum[rows, j + 1])
        if not el.any() or cum[rows[el], j].sum() <= 0:
            continue
        nb, db = cnt[:, el] @ cum[rows[el], j + 1], cnt[:, el] @ cum[rows[el], j]
        f[:, j] = np.where(db > 0, nb / np.where(db > 0, db, 1.0), pf_draw[:, j])
    return f


BOOT_COLS = ["n_companies", "delta_tri", "delta_com", "lo_tri", "hi_tri", "share_ge0_tri", "lo_com", "hi_com", "share_ge0_com"]


def quote_significance_intervals(vs: pd.DataFrame) -> pd.DataFrame:
    """Rows extension model (raw or s = 1.21) minus pre-specified BF: take the cluster-bootstrap columns from the
    significance tables, where the same comparison was drawn first, so the two tables cannot disagree."""
    sig = pd.concat([pd.read_csv(OUT / "coldstart_significance.csv").assign(boot_source="coldstart_significance.csv"),
                     pd.read_csv(OUT / "coldstart_curve_significance.csv").assign(boot_source="coldstart_curve_significance.csv")],
                    ignore_index=True)
    sig = sig[(sig.loss == "crps") & (sig.baseline == "coldstart_bf")].copy()
    sig["model"] = sig.model.str.replace("coldstart_", "", regex=False)
    sig = sig.set_index(["k", "model"])
    vs = vs.copy()
    vs["boot_source"] = "coldstart_vs_bf.csv"
    for i in vs.index[vs.baseline == "bf"]:
        r = sig.loc[(vs.at[i, "k"], vs.at[i, "model"])]
        # the same comparison: same per-triangle CRPS means
        assert abs(r.mean_model - vs.at[i, "mean_model"]) < 1e-9 and abs(r.mean_baseline - vs.at[i, "mean_baseline"]) < 1e-9
        for c in BOOT_COLS:
            vs.at[i, c] = r[c]
        vs.at[i, "rel_delta_tri"] = r.delta_tri / vs.at[i, "mean_baseline"]
        vs.at[i, "boot_source"] = r.boot_source
    return vs


def main() -> None:
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    obs, meta = load_all(p0.processed_dir)
    cm = pd.read_csv(OUT / "coldstart_curve_company_metrics.csv", low_memory=False)
    cm = cm[cm.split == "test"]
    ks = sorted(cm.k.unique())
    test = np.flatnonzero((meta.split == "test").to_numpy())
    rows = []
    for vi, v in enumerate(meta.vintage.unique()):
        for li, ln in enumerate(meta.line.unique()):
            peers = validation_peers(obs, meta, v, ln)
            prior = fit_bf_prior(peers, ln)
            ps = peer_stats(peers)
            pf_hat = np.where(ps["den"].sum(0) > 0, ps["num"].sum(0) / np.where(ps["den"].sum(0) > 0, ps["den"].sum(0), 1), 1.0)
            # peer resamples: shared by the triangles of this vintage and line
            pf_b, elr_b = peer_draws(ps, np.random.default_rng([SEED_DRAW, vi, li]))
            tg = load_targets(p0.processed_dir, v, ln)
            pos = {int(g): n for n, g in enumerate(tg["grcode"])}
            for i in test[(meta.vintage.to_numpy()[test] == v) & (meta.line.to_numpy()[test] == ln)]:
                o = obs[i]
                cum = np.asarray(o.paid_cum, float)
                for k in ks:
                    rng = np.random.default_rng([SEED_DRAW, int(i), int(k)])
                    c = comparator_points(o, k, pf_hat, prior)
                    y = retained_target(tg["reserve"][pos[int(o.grcode)]], o.ep_net, k) * c["ep_k"]
                    rk = np.arange(N - k, N)
                    e = np.asarray(o.ep_net, float)[rk]
                    z = np.exp(prior.log_sd * rng.standard_normal(S))
                    # peer pattern only
                    cdf_p = np.array([np.prod(pf_hat[LATEST[a]:]) for a in rk])
                    expo_p = float(np.sum(e * np.where(cdf_p > 0, 1 - 1 / np.where(cdf_p > 0, cdf_p, 1), 0)))
                    # parameter risk
                    f_b = own_factor_draws(cum, k, pf_b, rng)
                    cdf_b = np.stack([np.prod(f_b[:, LATEST[a]:], axis=1) for a in rk], axis=1)
                    unrep_b = np.where(cdf_b > 0, 1 - 1 / np.where(cdf_b > 0, cdf_b, 1), 0)
                    r_param = elr_b * z * (unrep_b @ e)
                    phi = ps["phi_rel"] * float(np.mean(e))
                    r_proc = process_draw(r_param, phi, rng)
                    meta_i = {"vintage": v, "line": ln, "grcode": int(o.grcode), "k": int(k)}
                    for name, pt, smp in (("bf_peer_pattern", prior.elr * expo_p, prior.elr * z * expo_p),
                                          ("bf_param", c["bf"], r_param), ("bf_param_process", c["bf"], r_proc)):
                        rows.append({**meta_i, "method": name, **company_metrics(pt, smp, y, c["ep_k"])})
    new = pd.DataFrame(rows)
    keep = ["vintage", "line", "grcode", "k", "method", "crps", "rre", "error", "cover_90", "cover_95", "width_95"]
    allm = pd.concat([cm[cm.method.isin(["coldstart_pfn", "coldstart_pfn_r8", "coldstart_bf"])][keep], new[keep]], ignore_index=True)
    allm["method"] = allm.method.str.replace("coldstart_", "", regex=False)
    summ = allm.groupby(["k", "method"]).agg(n=("crps", "size"), crps_mean=("crps", "mean"), crps_median=("crps", "median"),
                                             bias=("error", "mean"), cover_90=("cover_90", "mean"), cover_95=("cover_95", "mean"),
                                             width_95=("width_95", "mean")).reset_index()
    ref = summ[summ.method == "bf"].set_index("k").crps_mean
    summ["crps_rel_change_vs_bf"] = summ.crps_mean / summ.k.map(ref) - 1.0  # negative: lower mean CRPS than pre-specified BF
    summ.to_csv(OUT / "coldstart_bf_sensitivity.csv", index=False)

    wide = allm.pivot_table(index=KEY, columns="method", values="crps").reset_index()
    wide.to_csv(OUT / "coldstart_bf_sensitivity_crps.csv", index=False)
    rng = np.random.default_rng(SEED_BOOT)
    vs = []
    # k = 7, 9 were added later (second-round review): they come last so the other rows keep their random draws
    for k in [k for k in ks if k not in (7, 9)] + [k for k in ks if k in (7, 9)]:
        g = wide[wide.k == k]
        for m in ("pfn", "pfn_r8"):
            for b in ("bf", "bf_peer_pattern", "bf_param", "bf_param_process"):
                bt = boot((g[m] - g[b]).to_numpy(), g.grcode.to_numpy(), rng)
                vs.append({"k": k, "in_training_support": 3 <= k <= 10, "model": m, "baseline": b, "mean_model": g[m].mean(),
                           "mean_baseline": g[b].mean(), "rel_delta_tri": bt["delta_tri"] / g[b].mean(), **bt})
    vs = pd.DataFrame(vs).sort_values(["k", "model"], kind="stable").reset_index(drop=True)
    vs = quote_significance_intervals(vs)
    vs.to_csv(OUT / "coldstart_vs_bf.csv", index=False)

    piv = summ.pivot_table(index="k", columns="method", values=["crps_mean", "cover_95"])
    piv.columns = [f"{a}:{b}" for a, b in piv.columns]
    md = ["# 冷启动 BF 的敏感性分析：进展因子风险与过程风险（测试集打开后，第二轮审稿意见，post hoc）", "",
          "- bf：提交版本，只含 ELR 不确定性；bf_peer_pattern：只用同业进展模式；bf_param：加进展因子与 ELR 中位数的参数风险"
          "（同业公司重抽样 + 自身保留事故年重抽样）；bf_param_process：再加伽马过程风险。",
          "- 扩展模型的结果来自提交的预测，不变。", "", "## 各 k 的 CRPS 均值与 95% 覆盖率", "",
          md_table(piv.reset_index().astype({"k": str})), "",
          "## 扩展模型 − BF（CRPS，公司整群 bootstrap 1 万次）", "",
          md_table(vs[["k", "model", "baseline", "mean_model", "mean_baseline", "rel_delta_tri", "delta_tri", "lo_tri", "hi_tri",
                       "delta_com", "lo_com", "hi_com"]].astype({"k": str})), ""]
    (OUT / "coldstart_bf_sensitivity.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:8]))
    print(vs[vs.model == "pfn"][["k", "baseline", "mean_baseline", "rel_delta_tri", "lo_com", "hi_com"]].to_string(index=False))


if __name__ == "__main__":
    main()
