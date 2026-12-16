"""Analytic-posterior check (Phase 4 reviewer item P1, post hoc).

A network with the ReservingPFN architecture is trained only on the conjugate Poisson-Gamma prior
(src/prior_engine/conjugate.py, ablation conjugate_1m). On fresh triangles from that prior its predictive
distribution of r_total is compared with the exact posterior predictive (a convolution of negative binomials):
Wasserstein-1 distance, error of mean, standard deviation and quantiles (in posterior standard deviations), and
conditional coverage, i.e. the exact posterior mass inside the network's central intervals. Reference: a plug-in
predictive that ignores parameter uncertainty (Poisson with the posterior mean loss ratio).
Usage: python scripts/run_phase4_conjugate_check.py --run runs/phase4_ablation_conjugate_1m_...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_pfn_validation import md_table  # noqa: E402
from scripts.train_pfn import conjugate_sha, load_bar  # noqa: E402
from src.model.bar_distribution import BarDistribution  # noqa: E402
from src.model.reserving_pfn import PFNConfig, build_model, relative_log_ep  # noqa: E402
from src.prior_engine.conjugate import ConjugateConfig, generate_conjugate, observed_share, posterior_total_pmf  # noqa: E402

TAUS = (0.05, 0.25, 0.5, 0.75, 0.95, 0.995)
LEVELS = (0.5, 0.9, 0.95)
N_GRID = 3000


def plugin_pmf(cfg: ConjugateConfig, paid: np.ndarray, ep: np.ndarray, tol: float = 1e-12):
    bsh = observed_share(cfg)
    pmf = np.array([1.0])
    for i in range(1, 10):
        n_i = round(paid[i, 9 - i] * ep[i] / cfg.phi)
        lr = (cfg.alpha + n_i) / (cfg.beta + ep[i] * bsh[i] / cfg.phi)
        d = stats.poisson(lr * ep[i] * (1 - bsh[i]) / cfg.phi)
        pmf = np.convolve(pmf, d.pmf(np.arange(int(d.ppf(1 - tol)) + 2)))
    return cfg.phi * np.arange(pmf.size) / ep.sum(), pmf / pmf.sum()


def disc_cdf(x, p, z):
    c = np.cumsum(p)
    i = np.searchsorted(x, z, side="right") - 1
    return np.where(i >= 0, c[np.clip(i, 0, None)], 0.0)


def disc_quantile(x, p, t):
    return x[np.searchsorted(np.cumsum(p), t)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=None, help="fewer test triangles (smoke test)")
    ap.add_argument("--out", default="reports/phase4")
    args = ap.parse_args()
    cfg_all = yaml.safe_load((ROOT / "configs/phase3_pfn.yaml").read_text(encoding="utf-8"))
    cc, prior = cfg_all["conjugate_check"], ConjugateConfig.from_dict(cfg_all["conjugate_prior"])
    bar = load_bar({**cfg_all, "borders": {**cfg_all["borders"], "out": cfg_all["ablations"]["conjugate_1m"]["borders_out"]}},
                   conjugate_sha(cfg_all))
    bar1 = BarDistribution(bar.edges[-1:].clone(), bar.tail_scale[-1:].clone())
    ck = torch.load(Path(args.run) / "best.pt", map_location="cpu", weights_only=False)
    assert ck.get("ablation") == "conjugate_1m", "not the conjugate-check checkpoint"
    model = build_model(PFNConfig.from_dict(ck["model_cfg"]))
    model.load_state_dict(ck["model"])
    model.eval()

    b = generate_conjugate(prior, args.n or int(cc["test_n"]), torch.Generator().manual_seed(int(cc["test_seed"])))
    with torch.no_grad():
        logits = torch.cat([model(b.tokens[k:k + 500], relative_log_ep(b.ep[k:k + 500])) for k in range(0, len(b), 500)])
    lg1 = logits[:, -1:, :].contiguous()
    y_real = b.target_r_total.numpy().astype(float)
    rows = []
    for k in range(len(b)):
        paid, ep = b.paid_cum[k].double().numpy(), b.ep[k].double().numpy()
        x, p = posterior_total_pmf(prior, paid, ep)
        xp, pp = plugin_pmf(prior, paid, ep)
        mu = float((x * p).sum())
        sd = float(np.sqrt(((x - mu) ** 2 * p).sum()))
        lo = min(x[np.searchsorted(np.cumsum(p), 1e-7)], float(bar1.quantile(lg1[k:k + 1], 1e-5)[0, 0]))
        hi = max(x[np.searchsorted(np.cumsum(p), 1 - 1e-7)], float(bar1.quantile(lg1[k:k + 1], 1 - 1e-5)[0, 0]))
        z = np.linspace(lo, hi, N_GRID)
        dz = z[1] - z[0]
        with torch.no_grad():
            f_net = bar1.cdf(lg1[k:k + 1].expand(N_GRID, -1, -1), torch.as_tensor(z, dtype=torch.float32).view(-1, 1))[:, 0].numpy()
        f_true, f_plug = disc_cdf(x, p, z), disc_cdf(xp, pp, z)
        u = (np.arange(2000) + 0.5) / 2000
        with torch.no_grad():
            qn = bar1.quantile(lg1[k:k + 1], torch.as_tensor(u, dtype=torch.float32).view(-1, 1))[:, 0].numpy()
        r = {"triangle": k, "post_mean": mu, "post_sd": sd, "net_mean": float(qn.mean()), "net_sd": float(qn.std()),
             "plugin_sd": float(np.sqrt(((xp - (xp * pp).sum()) ** 2 * pp).sum())),
             "w1_net": float(np.abs(f_net - f_true).sum() * dz), "w1_plugin": float(np.abs(f_plug - f_true).sum() * dz)}
        step = (z >= y_real[k]).astype(float)
        r["crps_net"], r["crps_exact"] = float(((f_net - step) ** 2).sum() * dz), float(((f_true - step) ** 2).sum() * dz)
        for t in TAUS:
            with torch.no_grad():
                qt = float(bar1.quantile(lg1[k:k + 1], t)[0, 0])
            r[f"qerr_{t:g}"] = (qt - disc_quantile(x, p, t)) / sd
        for lv in LEVELS:
            with torch.no_grad():
                a = float(bar1.quantile(lg1[k:k + 1], (1 - lv) / 2)[0, 0])
                c = float(bar1.quantile(lg1[k:k + 1], (1 + lv) / 2)[0, 0])
            r[f"cond_cover_{lv:g}"] = float(p[(x >= a) & (x <= c)].sum())
            r[f"real_cover_{lv:g}"] = float(a <= y_real[k] <= c)
        rows.append(r)
    d = pd.DataFrame(rows)
    d["mean_err_sd"] = (d.net_mean - d.post_mean) / d.post_sd
    d["sd_ratio"] = d.net_sd / d.post_sd
    d["w1_net_sd"], d["w1_plugin_sd"] = d.w1_net / d.post_sd, d.w1_plugin / d.post_sd
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "conjugate_check.csv", index=False)
    summ = []
    for c in ["w1_net_sd", "w1_plugin_sd", "mean_err_sd", "sd_ratio", *[f"qerr_{t:g}" for t in TAUS],
              *[f"cond_cover_{lv:g}" for lv in LEVELS], *[f"real_cover_{lv:g}" for lv in LEVELS], "crps_net", "crps_exact"]:
        summ.append({"metric": c, "mean": d[c].mean(), "p10": d[c].quantile(0.1), "median": d[c].median(), "p90": d[c].quantile(0.9)})
    s = pd.DataFrame(summ)
    info = {"run": args.run, "triangles_trained": ck["triangles"], "test_n": len(d), "test_seed": int(cc["test_seed"]),
            "crps_ratio_net_over_exact": float(d.crps_net.mean() / d.crps_exact.mean())}
    (out / "conjugate_check.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    md = ["# 解析后验检验（共轭 Poisson–Gamma 先验；审稿意见 P1，事后分析）", "",
          f"- 网络结构与 ReservingPFN 相同，只在共轭先验上训练（{ck['triangles']:,} 个三角形）；在 {len(d)} 个新抽取的三角形上与精确后验预测分布比较。",
          "- w1_*_sd：Wasserstein-1 距离除以精确后验标准差；plugin 为忽略参数不确定性的代入式预测分布，作为距离大小的参照。",
          "- qerr：网络分位数减精确分位数，单位为后验标准差。cond_cover：精确后验落在网络中心区间内的概率（理想值等于名义水平）。",
          f"- 网络 CRPS 均值 / 精确后验 CRPS 均值 = {info['crps_ratio_net_over_exact']:.4f}（精确后验是贝叶斯最优，比值不应低于 1 太多）。", "",
          md_table(s), ""]
    (out / "conjugate_check.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
