"""Step 3A / 3B checks of a trained ReservingPFN (docs/phase3_model_design.md section 6).

    uv run python scripts/eval_pfn_validation.py --run runs/phase3_3a_<stamp>

1. Synthetic validation set (fixed seed): loss curve, PIT histograms, interval coverage.
2. Real VALIDATION companies only (Phase 3 never opens a test-fold company): predictions are
   saved before any target is read; then the Phase 1 metrics on r_total are computed and set
   beside the Phase 1 baselines for the same companies (reports/phase1_company_metrics.csv).
3. Actuarial sanity check: a large claim added on the latest diagonal of one accident year.

Outputs go to the run directory and, with --report, to reports/phase3<stage>_*.
Point estimate (rule R7, after 3A): predictive median for 3B; 3A keeps the mean it was reported with.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts.train_pfn import load_bar, synthetic_set  # noqa: E402
from src.data.pipeline import Phase0Config, load_targets, observed_triangles  # noqa: E402
from src.data.schedule_p import LATEST_LAG, ObservedTriangle, extract_features  # noqa: E402
from src.eval.metrics import LEVELS  # noqa: E402
from src.model.reserving_pfn import QUERY_AY, QUERY_NAMES, PFNConfig, ReservingPFN, relative_log_ep  # noqa: E402
from src.prior_engine.generator import PriorConfig  # noqa: E402
from src.prior_engine.ppc import LINES, VINTAGES  # noqa: E402
from src.utils.device import select_device  # noqa: E402
from src.utils.run_record import start_run, write_manifest  # noqa: E402

SPARSE_MAX_POSITIVE_CELLS = 27  # docs/preregistration.md R3
METHOD_LABEL = {"reserving_pfn_3a": "ReservingPFN 3A", "reserving_pfn_3b": "ReservingPFN 3B", "mack": "Mack", "odp_bootstrap": "ODP Bootstrap", "bf": "BF",
                "bayes_csr": "Bayes CSR", "deep_triangle": "DeepTriangle"}


def allowed_splits() -> tuple[str, ...]:
    """Phase 3 reads validation companies only (R2 and the Phase 3 design, section 6)."""
    return ("validation",)


def load_validation(processed_dir: Path) -> tuple[list[ObservedTriangle], pd.DataFrame]:
    splits = allowed_splits()
    assert splits == ("validation",)
    obs, rows = [], []
    for v in VINTAGES:
        for ln in LINES:
            tri, split = observed_triangles(processed_dir, v, ln)
            for o, s in zip(tri, split):
                if s in splits:
                    obs.append(o)
                    pos = int(np.sum(np.nan_to_num(o.paid_cum) > 0))
                    rows.append({"vintage": v, "line": ln, "grcode": o.grcode, "split": s, "n_pos_paid": pos,
                                 "stratum": "sparse" if pos <= SPARSE_MAX_POSITIVE_CELLS else "non_sparse"})
    meta = pd.DataFrame(rows)
    assert set(meta["split"]) == {"validation"}
    return obs, meta


def inputs(obs: list[ObservedTriangle]) -> tuple[torch.Tensor, torch.Tensor]:
    tok = torch.as_tensor(np.stack([extract_features(o) for o in obs]), dtype=torch.float32)
    ep = torch.as_tensor(np.stack([o.ep_net for o in obs]), dtype=torch.float32)
    if not torch.isfinite(tok).all():
        raise ValueError("non-finite tokens")
    return tok, relative_log_ep(ep)


@torch.no_grad()
def predict(model, bar, tok, rel, device, batch=512) -> torch.Tensor:
    out = [model(tok[k:k + batch].to(device), rel[k:k + batch].to(device)).cpu() for k in range(0, len(tok), batch)]
    return torch.cat(out)


def metrics_rows(bar_cpu, logits: torch.Tensor, y: np.ndarray, point: str = "mean") -> list[dict]:
    """Phase 1 metric columns on r_total, from the exact predictive distribution."""
    q = -1
    yt = torch.as_tensor(y, dtype=torch.float32).view(-1, 1).expand(-1, len(QUERY_NAMES)).contiguous()
    mean = bar_cpu.mean(logits)[:, q].numpy()
    med = bar_cpu.quantile(logits, 0.5)[:, q].numpy()
    pt = med if point == "median" else mean
    crps = bar_cpu.crps(logits, yt)[:, q].numpy()
    pit = bar_cpu.cdf(logits, yt)[:, q].numpy()
    rows = []
    for k in range(len(y)):
        r = {"true_reserve_lr": float(y[k]), "point_lr": float(pt[k]), "error": float(pt[k] - y[k]),
             "rre": float(abs(pt[k] - y[k])), "ape": float(abs(pt[k] - y[k]) / abs(y[k])) if y[k] != 0 else np.nan,
             "mean_lr": float(mean[k]), "median_lr": float(med[k]), "rre_mean_point": float(abs(mean[k] - y[k])),
             "crps": float(crps[k]), "pit": float(pit[k])}
        rows.append(r)
    for lv in LEVELS:
        lo = bar_cpu.quantile(logits, (1 - lv) / 2)[:, q].numpy()
        hi = bar_cpu.quantile(logits, (1 + lv) / 2)[:, q].numpy()
        tag = f"{lv * 100:g}".replace(".", "_")
        for k in range(len(y)):
            rows[k][f"cover_{tag}"] = float(lo[k] <= y[k] <= hi[k])
            rows[k][f"width_{tag}"] = float(hi[k] - lo[k])
    return rows


def summarise(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by, sort=False)
    out = g.agg(n=("rre", "size"), rre_mean=("rre", "mean"), rre_median=("rre", "median"),
                bias=("error", "mean"), mdape=("ape", lambda s: 100 * s.median()), crps_mean=("crps", "mean"),
                crps_median=("crps", "median"), cover_75=("cover_75", "mean"), cover_90=("cover_90", "mean"),
                cover_95=("cover_95", "mean"), cover_99_5=("cover_99_5", "mean"), width_95=("width_95", "mean"))
    return out.reset_index()


def md_table(df: pd.DataFrame, digits: int = 4) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def synthetic_calibration(model, bar, val, device, out_dir: Path) -> dict:
    logits = predict(model, bar, val["tokens"], val["rel_ep"], device, batch=2000)
    bar_cpu = bar.to("cpu")
    y = val["y"]
    pit = bar_cpu.cdf(logits, y).numpy()
    cover = {}
    for lv in LEVELS:
        lo = bar_cpu.quantile(logits, (1 - lv) / 2)
        hi = bar_cpu.quantile(logits, (1 + lv) / 2)
        inside = ((y >= lo) & (y <= hi)).float().mean(0).numpy()
        cover[f"{lv:g}"] = {"r_total": float(inside[-1]), "ay_mean": float(inside[:-1].mean())}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].hist(pit[:, -1], bins=20, range=(0, 1), color="#4C72B0", alpha=0.8)
    ax[0].set_title("PIT of r_total (synthetic validation)")
    ax[1].hist(pit[:, :-1].ravel(), bins=20, range=(0, 1), color="#55A868", alpha=0.8)
    ax[1].set_title("PIT of r_i, AY 2-10 pooled (synthetic validation)")
    for a in ax:
        a.axhline(len(pit) / 20 * (1 if a is ax[0] else 9), color="k", ls=":", lw=1)
    fig.tight_layout()
    fig.savefig(out_dir / "synthetic_pit.png", dpi=130)
    plt.close(fig)
    return cover


def loss_curve(run: Path, out_dir: Path) -> None:
    m = pd.read_csv(run / "train_metrics.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(m["triangles"], m["train_loss"], lw=1, label="train (running mean)")
    v = m.dropna(subset=["val_loss"])
    ax[0].plot(v["triangles"], v["val_loss"], "o-", ms=3, label="synthetic validation")
    ax[0].set_xlabel("synthetic triangles seen")
    ax[0].set_ylabel("weighted NLL")
    ax[0].legend()
    ax[1].plot(v["triangles"], v["val_crps_total"], "o-", ms=3, color="#C44E52")
    ax[1].set_xlabel("synthetic triangles seen")
    ax[1].set_ylabel("CRPS of r_total (synthetic validation)")
    fig.tight_layout()
    fig.savefig(out_dir / "loss_curve.png", dpi=130)
    plt.close(fig)


def sanity_check(model, bar, obs, meta, cfg_eval, device, out_dir: Path) -> pd.DataFrame:
    """Add a large claim, a share of EP_i, to paid and incurred in the latest-diagonal cell of one AY."""
    ay = int(cfg_eval["sanity_ay"])
    i, j = ay - 1, LATEST_LAG[ay - 1] - 1
    qpos = QUERY_AY.index(i)
    fr = list(cfg_eval["sanity_bump_frac"])
    sel = [k for k in range(len(obs)) if meta.loc[k, "line"] == cfg_eval["mvp_line"]]
    bar_cpu = bar.to("cpu")
    rows = []
    for k in sel:
        o = obs[k]
        variants = []
        for f in fr:
            add = f * o.ep_net[i]
            paid, inc = o.paid_cum.copy(), o.incurred_total.copy()
            paid[i, j] += add
            inc[i, j] += add
            variants.append(ObservedTriangle(o.vintage, o.line, o.grcode, o.ep_net, paid, inc, o.bulk))
        tok, rel = inputs(variants)
        lg = predict(model, bar, tok, rel, device)
        mean = bar_cpu.mean(lg).numpy()
        var95 = bar_cpu.quantile(lg, 0.95).numpy()
        for n, f in enumerate(fr):
            rows.append({"vintage": o.vintage, "grcode": o.grcode, "bump_frac": f, "mean_ay": mean[n, qpos],
                         "var95_ay": var95[n, qpos], "mean_total": mean[n, -1], "var95_total": var95[n, -1]})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for (v, g), grp in df.groupby(["vintage", "grcode"]):
        ax[0].plot(grp["bump_frac"], grp["mean_ay"], lw=0.8, alpha=0.7)
        ax[1].plot(grp["bump_frac"], grp["var95_ay"], lw=0.8, alpha=0.7)
    ax[0].set_title(f"posterior mean of r_AY{ay}")
    ax[1].set_title(f"95% VaR of r_AY{ay}")
    for a in ax:
        a.set_xlabel(f"large claim added to AY{ay}, latest diagonal (share of EP)")
    fig.tight_layout()
    fig.savefig(out_dir / "sanity_large_claim.png", dpi=130)
    plt.close(fig)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="training run directory")
    ap.add_argument("--config", default="configs/phase3_pfn.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--report", action="store_true", help="also write reports/phase3<stage>_*")
    ap.add_argument("--stage", choices=["3a", "3b"], default="3a")
    args = ap.parse_args()

    run = (ROOT / args.run).resolve() if not Path(args.run).is_absolute() else Path(args.run)
    cfg_all = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    prior = PriorConfig.from_dict(yaml.safe_load((ROOT / cfg_all["prior_config"]).read_text(encoding="utf-8"))["prior"])
    tag = f"phase{args.stage}"
    point = "median" if args.stage == "3b" else "mean"
    out_run, log = start_run(f"{tag}_eval", {**cfg_all, "train_run": str(run), "point": point})
    device = select_device(args.device)
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    model = ReservingPFN(PFNConfig.from_dict(ck["model_cfg"]))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    bar = load_bar(cfg_all).to(device)
    log.info("checkpoint step %d (%d triangles), synthetic val %s", ck["step"], ck["triangles"], ck["val"])
    plot_dir = ROOT / "reports" / f"{tag}_plots" if args.report else out_run / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # 1. synthetic validation
    loss_curve(run, plot_dir)
    sv = cfg_all["synthetic_val"]
    cover = synthetic_calibration(model, bar.to(device), synthetic_set(prior, int(sv["n"]), int(sv["seed"])), device, plot_dir)
    log.info("synthetic coverage %s", cover)

    # 2. real validation companies: predict and save before reading any target
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    obs, meta = load_validation(p0.processed_dir)
    tok, rel = inputs(obs)
    bar = bar.to(device)
    logits = predict(model, bar, tok, rel, device)
    np.savez(out_run / "predictions.npz", logits=logits.numpy(), grcode=meta["grcode"].to_numpy(),
             vintage=meta["vintage"].to_numpy(), line=meta["line"].to_numpy())
    meta.to_csv(out_run / "prediction_index.csv", index=False)
    log.info("saved predictions for %d validation triangles before reading targets", len(meta))

    y = np.empty(len(meta))
    for (v, ln), grp in meta.groupby(["vintage", "line"], sort=False):
        t = load_targets(p0.processed_dir, v, ln)
        pos = {int(g): n for n, g in enumerate(t["grcode"])}
        for k in grp.index:
            n = pos[int(meta.loc[k, "grcode"])]
            y[k] = float(t["reserve_total_lr"][n])  # Phase 0: sum_i R_i / sum of EP over all 10 AYs
    rows = metrics_rows(bar.to("cpu"), logits, y, point)
    pfn = pd.concat([meta.reset_index(drop=True), pd.DataFrame(rows)], axis=1).assign(method=f"reserving_pfn_{args.stage}")

    p1 = pd.read_csv(ROOT / "reports/phase1_company_metrics.csv")
    p1 = p1[p1["split"] == "validation"].merge(meta[["vintage", "line", "grcode", "stratum", "n_pos_paid"]],
                                                on=["vintage", "line", "grcode"], how="inner")
    chk = p1[p1["method"] == "mack"].merge(pfn[["vintage", "line", "grcode", "true_reserve_lr"]], on=["vintage", "line", "grcode"])
    max_dy = float(np.max(np.abs(chk["true_reserve_lr_x"] - chk["true_reserve_lr_y"]))) if len(chk) else float("nan")
    log.info("target check vs Phase 1 true_reserve_lr: max abs diff %.3g over %d triangles", max_dy, len(chk))
    allm = pd.concat([pfn, p1[pfn.columns.intersection(p1.columns)]], ignore_index=True)
    allm.to_csv(out_run / "company_metrics.csv", index=False)

    mvp = cfg_all["eval"]["mvp_line"]
    tabs = {
        f"{mvp}（主检验，验证集）": summarise(allm[allm["line"] == mvp], ["method"]),
        "全部验证集": summarise(allm, ["method"]),
        "全部验证集 × 数据期": summarise(allm, ["vintage", "method"]),
        "全部验证集 × R3 分层": summarise(allm, ["stratum", "method"]),
        "全部验证集 × 险种": summarise(allm, ["line", "method"]),
    }
    for t in tabs.values():
        t["method"] = t["method"].map(METHOD_LABEL)

    # 3. sanity check
    san = sanity_check(model, bar, obs, meta, cfg_all["eval"], device, plot_dir)
    san.to_csv(out_run / "sanity_large_claim.csv", index=False)
    mono = {}
    for col in ["mean_ay", "var95_ay", "mean_total", "var95_total"]:
        d = san.sort_values("bump_frac").groupby(["vintage", "grcode"])[col].apply(lambda s: bool(np.all(np.diff(s.to_numpy()) >= -1e-6)))
        mono[col] = f"{int(d.sum())}/{len(d)}"
    def r7_ok(v):
        v = v.to_numpy()
        return bool(v[-1] > v[0] and np.all(np.diff(v) >= -0.01))
    r7 = {c: san.sort_values("bump_frac").groupby(["vintage", "grcode"])[c].apply(r7_ok) for c in ["mean_ay", "var95_ay"]}
    r7_pass = all(int(v.sum()) >= 27 for v in r7.values())
    mono["R7"] = f"均值 {int(r7['mean_ay'].sum())}/{len(r7['mean_ay'])}，95% VaR {int(r7['var95_ay'].sum())}/{len(r7['var95_ay'])}，{'达标' if r7_pass else '未达标'}（标准：至少 27 家整体上升且单步回落不超过 0.01）"

    m = pd.read_csv(run / "train_metrics.csv").dropna(subset=["val_loss"])
    tail = m.tail(4)
    lines = [
        f"# Step {args.stage.upper()} 自动结果（ReservingPFN）", "",
        f"- 点估计：{'预测中位数（规则 R7）' if point == 'median' else '预测均值'}；另一种点估计的 RRE 见 company_metrics.csv 的 mean_lr / median_lr 列",
        f"- 训练运行：`{run.relative_to(ROOT).as_posix()}`；所用 checkpoint：第 {ck['step']} 步（{ck['triangles']:,} 个合成三角形），按合成验证集损失选出",
        f"- 合成验证集（{int(sv['n']):,} 个，固定种子）：最后 4 次评估的损失 " + "，".join(f"{v:.4f}" for v in tail["val_loss"]),
        "- 合成验证集区间覆盖率（r_total / 事故年平均）：" + "；".join(f"{k}: {v['r_total']:.3f} / {v['ay_mean']:.3f}" for k, v in cover.items()),
        f"- 真实验证集三角形：{len(meta)} 个（只读验证集公司；测试集公司未被打开）；目标值与 Phase 1 的 true_reserve_lr 最大差异 {max_dy:.2e}",
        f"- 精算直觉检查（{mvp} 验证集，AY{cfg_all['eval']['sanity_ay']} 最新对角线加大案，保费比例 {cfg_all['eval']['sanity_bump_frac']}）：单调不降的三角形数 "
        + "，".join(f"{k} {v}" for k, v in mono.items()), "",
        "指标均在 r_total（总准备金 / 10 个事故年保费之和）上计算，与 Phase 1 相同。ReservingPFN 的点估计是预测分布的均值，CRPS、覆盖率和分位数都由分箱分布解析计算。"
        "BF 与 DeepTriangle 在 Phase 1 用验证集公司上三角训练过，在这里对它们有利。", "",
    ]
    for name, t in tabs.items():
        lines += [f"## {name}", "", md_table(t), ""]
    md = "\n".join(lines)
    (out_run / f"{tag}_summary.md").write_text(md, encoding="utf-8")
    files = [out_run / f"{tag}_summary.md", out_run / "company_metrics.csv", out_run / "predictions.npz",
             out_run / "sanity_large_claim.csv"] + sorted(plot_dir.glob("*.png"))
    if args.report:
        (ROOT / f"reports/{tag}_summary.md").write_text(md, encoding="utf-8")
        allm.to_csv(ROOT / f"reports/{tag}_company_metrics.csv", index=False)
        san.to_csv(ROOT / f"reports/{tag}_sanity_large_claim.csv", index=False)
        files += [ROOT / f"reports/{tag}_summary.md", ROOT / f"reports/{tag}_company_metrics.csv",
                  ROOT / f"reports/{tag}_sanity_large_claim.csv"]
    (out_run / "synthetic_coverage.json").write_text(json.dumps(cover, indent=2), encoding="utf-8")
    write_manifest(out_run, files + [out_run / "synthetic_coverage.json"])
    print(f"summary: {out_run / f'{tag}_summary.md'}")


if __name__ == "__main__":
    main()
