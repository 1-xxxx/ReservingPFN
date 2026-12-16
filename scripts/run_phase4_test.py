"""Phase 4 step 4.2: one-time test-fold evaluation of the frozen ReservingPFN (docs/preregistration.md R9).

First run (no --rescore): predicts every validation and test triangle with the frozen 3B checkpoint on CPU,
writes reports/phase4/pfn_predictions.npz BEFORE any target is read, and refuses to run if that file exists.
--rescore: re-scores from the saved predictions (checks their SHA-256), so every table can be reproduced.

Outputs (reports/phase4/): company_metrics.csv (all methods, both folds), summary tables, significance.csv,
summary.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_pfn_validation import inputs, md_table, metrics_rows  # noqa: E402
from scripts.train_pfn import load_bar  # noqa: E402
from src.data.pipeline import Phase0Config, load_targets, observed_triangles  # noqa: E402
from src.data.schedule_p import UPPER_MASK  # noqa: E402
from src.eval.calibration import ScaledBar  # noqa: E402
from src.eval.significance import diebold_mariano, holm, wilcoxon_p  # noqa: E402
from src.model.reserving_pfn import PFNConfig, ReservingPFN  # noqa: E402
from src.prior_engine.ppc import LINES, VINTAGES  # noqa: E402
from scripts.eval_pfn_validation import SPARSE_MAX_POSITIVE_CELLS  # noqa: E402

OUT = ROOT / "reports/phase4"
PRED = OUT / "pfn_predictions.npz"
CKPT = ROOT / "models/reservingpfn_3b.pt"  # copy of runs/phase3_3b_20261215T175720Z/best.pt (same SHA-256)
P1_RUN = ROOT / "runs/phase1_20261215T031556Z"
TAUS = (0.0025, 0.025, 0.05, 0.125, 0.875, 0.95, 0.975, 0.9975)
BASELINES = ("mack", "odp_bootstrap", "bf", "bayes_csr", "deep_triangle")
LABEL = {"pfn": "ReservingPFN", "pfn_r8": "ReservingPFN + R8", "mack": "Mack", "odp_bootstrap": "ODP Bootstrap",
         "bf": "BF", "bayes_csr": "Bayes CSR", "bayes_csr_r4": "Bayes CSR (R4)", "deep_triangle": "DeepTriangle"}
R4_MIN_CELLS = 5


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_all(processed: Path) -> tuple[list, pd.DataFrame]:
    obs, rows = [], []
    for v in VINTAGES:
        for ln in LINES:
            tri, split = observed_triangles(processed, v, ln)
            for o, s in zip(tri, split):
                obs.append(o)
                pos = int(np.sum(UPPER_MASK & np.isfinite(o.paid_cum) & (o.paid_cum > 0)))
                inc = np.diff(np.nan_to_num(o.paid_cum), axis=1)
                upper_inc = UPPER_MASK[:, 1:]
                rows.append({"vintage": v, "line": ln, "grcode": int(o.grcode), "split": s, "n_pos_paid": pos,
                             "stratum": "sparse" if pos <= SPARSE_MAX_POSITIVE_CELLS else "non_sparse",
                             "neg_paid_inc": bool(np.any(inc[upper_inc] < 0)),
                             "ep_total": float(np.nansum(o.ep_net))})
    return obs, pd.DataFrame(rows)


def predict_once(obs, meta) -> None:
    if PRED.exists():
        raise SystemExit(f"{PRED} exists: the test fold is predicted once only (R9). Use --rescore.")
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = ReservingPFN(PFNConfig.from_dict(ck["model_cfg"]))
    model.load_state_dict(ck["model"])
    model.eval()
    tok, rel = inputs(obs)
    with torch.no_grad():
        logits = torch.cat([model(tok[k:k + 256], rel[k:k + 256]) for k in range(0, len(tok), 256)])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRED, logits=logits.numpy(), vintage=meta.vintage.to_numpy(), line=meta.line.to_numpy(),
                        grcode=meta.grcode.to_numpy(), split=meta.split.to_numpy())
    info = {"checkpoint": CKPT.relative_to(ROOT).as_posix(), "checkpoint_sha256": sha(CKPT),
            "predictions_sha256": sha(PRED), "n": int(len(meta)), "n_test": int((meta.split == "test").sum())}
    (OUT / "pfn_predictions.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("saved predictions before reading targets:", info)


def targets(processed: Path, meta: pd.DataFrame) -> np.ndarray:
    y = np.empty(len(meta))
    for (v, ln), grp in meta.groupby(["vintage", "line"], sort=False):
        t = load_targets(processed, v, ln)
        pos = {int(g): n for n, g in enumerate(t["grcode"])}
        for k in grp.index:
            y[k] = float(t["reserve_total_lr"][pos[int(meta.loc[k, "grcode"])]])
    return y


def pfn_rows(bar, logits, y, meta, s) -> pd.DataFrame:
    out = []
    yt = torch.as_tensor(y, dtype=torch.float32).view(-1, 1).expand(-1, logits.shape[1]).contiguous()
    for name, b in [("pfn", bar), ("pfn_r8", ScaledBar(bar, s))]:
        df = pd.concat([meta.reset_index(drop=True), pd.DataFrame(metrics_rows(b, logits, y, "median"))], axis=1)
        for tau in TAUS:
            q = b.quantile(logits, tau)[:, -1].numpy()
            d = y - q
            df[f"pinball_{tau:g}"] = np.maximum(tau * d, (tau - 1) * d)
        out.append(df.assign(method=name))
    return pd.concat(out, ignore_index=True)


def baseline_rows(meta: pd.DataFrame) -> pd.DataFrame:
    p1 = pd.read_csv(ROOT / "reports/phase1_company_metrics.csv")
    p1["grcode"] = p1["grcode"].astype(int)
    p1 = p1.drop(columns=["split"]).merge(meta, on=["vintage", "line", "grcode"], how="inner")
    qfile = OUT / "baseline_quantiles.csv"  # compact copy of what the pinball loss needs from Phase 1 samples
    qcols = [f"q_{t:g}" for t in TAUS]
    if (P1_RUN / "predictions").exists():
        pin = []
        for v in VINTAGES:
            for ln in LINES:
                for m in BASELINES:
                    z = np.load(P1_RUN / "predictions" / v / ln / f"{m}.npz", allow_pickle=True)
                    for g, smp in zip(z["grcode"], z["total_samples"]):
                        ok = np.isfinite(smp)
                        q = np.quantile(smp[ok], TAUS) if ok.any() else np.full(len(TAUS), np.nan)
                        pin.append({"vintage": v, "line": ln, "grcode": int(g), "method": m, **dict(zip(qcols, q))})
        pin = pd.DataFrame(pin)
        if OUT == ROOT / "reports/phase4":
            pin.to_csv(qfile, index=False, float_format="%.17g")
    else:
        pin = pd.read_csv(qfile)
    pin = pin.merge(p1[["vintage", "line", "grcode", "method", "true_reserve_lr", "ep_total"]],
                    on=["vintage", "line", "grcode", "method"], how="inner")
    for tau, qc in zip(TAUS, qcols):
        d = pin.true_reserve_lr - pin[qc] / pin.ep_total
        pin[f"pinball_{tau:g}"] = np.maximum(tau * d, (tau - 1) * d)
    pin = pin.drop(columns=qcols)
    p1 = p1.merge(pin.drop(columns=["true_reserve_lr", "ep_total"]), on=["vintage", "line", "grcode", "method"])
    # R4: Bayes CSR with fewer than 5 positive likelihood cells -> failed, point mass at the chain-ladder reserve
    csr = p1[p1.method == "bayes_csr"].copy()
    cl = p1[p1.method == "mack"].set_index(["vintage", "line", "grcode"])["point_lr"]
    hit = csr.n_pos_paid < R4_MIN_CELLS
    for k in csr.index[hit]:
        y, pt = csr.at[k, "true_reserve_lr"], cl.loc[(csr.at[k, "vintage"], csr.at[k, "line"], csr.at[k, "grcode"])]
        csr.loc[k, ["point_lr", "error", "rre", "crps"]] = [pt, pt - y, abs(pt - y), abs(pt - y)]
        csr.loc[k, "ape"] = abs(pt - y) / abs(y) if y != 0 else np.nan
        csr.loc[k, "pit"] = 1.0 if pt < y else (0.0 if pt > y else 0.5)
        for c in [c for c in csr.columns if c.startswith("cover_")]:
            csr.loc[k, c] = float(pt == y)
        for c in [c for c in csr.columns if c.startswith("width_")]:
            csr.loc[k, c] = 0.0
        for tau in TAUS:
            d = y - pt
            csr.loc[k, f"pinball_{tau:g}"] = max(tau * d, (tau - 1) * d)
        csr.loc[k, "status"] = "failed_r4"
    p1 = pd.concat([p1, csr.assign(method="bayes_csr_r4")], ignore_index=True)
    return p1


def summarise(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    pcols = [f"pinball_{t:g}" for t in TAUS]
    d = df.assign(pinball=df[pcols].mean(axis=1))
    g = d.groupby(by, sort=False)
    # n_mdape: triangles with a non-zero true reserve (APE undefined at 0). Mean interval widths at all four R9
    # levels; width_75, width_90, width_99_5 and n_mdape were added in the third review round (the old columns
    # are unchanged).
    out = g.agg(n=("rre", "size"), rre_mean=("rre", "mean"), rre_median=("rre", "median"), bias=("error", "mean"),
                mdape=("ape", lambda s: 100 * s.median()), crps_mean=("crps", "mean"), crps_median=("crps", "median"),
                pinball=("pinball", "mean"), cover_75=("cover_75", "mean"), cover_90=("cover_90", "mean"),
                cover_95=("cover_95", "mean"), cover_99_5=("cover_99_5", "mean"), width_95=("width_95", "mean"),
                n_mdape=("ape", "count"), width_75=("width_75", "mean"), width_90=("width_90", "mean"),
                width_99_5=("width_99_5", "mean"))
    return out.reset_index()


def significance(df: pd.DataFrame, groups: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    key = ["vintage", "line", "grcode"]
    for gname, mask in groups.items():
        sub = df[mask]
        for model in ("pfn", "pfn_r8"):
            a = sub[sub.method == model].set_index(key)
            for loss in ("crps", "rre"):
                block = []
                for base in (*BASELINES, "bayes_csr_r4"):
                    b = sub[sub.method == base].set_index(key)
                    j = a[[loss]].join(b[[loss]], rsuffix="_b", how="inner").dropna()
                    z, p_dm = diebold_mariano(j[loss].to_numpy(), j[f"{loss}_b"].to_numpy())
                    block.append({"group": gname, "model": model, "loss": loss, "baseline": base, "n": len(j),
                                  "mean_model": j[loss].mean(), "mean_baseline": j[f"{loss}_b"].mean(),
                                  "median_diff": float(np.median(j[loss] - j[f"{loss}_b"])),
                                  "share_model_better": float(np.mean(j[loss] < j[f"{loss}_b"])),
                                  "dm_stat": z, "p_dm": p_dm,
                                  "p_wilcoxon": wilcoxon_p(j[loss].to_numpy(), j[f"{loss}_b"].to_numpy())})
                blk = pd.DataFrame(block)
                blk["p_dm_holm"] = holm(blk.p_dm.to_numpy())
                blk["p_wilcoxon_holm"] = holm(blk.p_wilcoxon.to_numpy())
                rows.append(blk)
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore", action="store_true", help="score the saved predictions again")
    ap.add_argument("--smoke", action="store_true", help="validation companies only, outputs to runs/ (R2)")
    args = ap.parse_args()
    global OUT, PRED
    if args.smoke:
        import datetime as _dt
        OUT = ROOT / "runs" / ("phase4_smoke_" + _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
        PRED = OUT / "pfn_predictions.npz"
    cfg = yaml.safe_load(open(ROOT / "configs/phase3_pfn.yaml", encoding="utf-8"))
    s = float(yaml.safe_load(open(ROOT / "configs/phase4_r8.yaml", encoding="utf-8"))["s"])
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    obs, meta = load_all(p0.processed_dir)
    if args.smoke:  # R2: smoke runs never touch test companies
        keep = (meta.split == "validation").to_numpy()
        obs = [o for o, k in zip(obs, keep) if k]
        meta = meta[keep].reset_index(drop=True)
        assert set(meta.split) == {"validation"}
    if not args.rescore:
        predict_once(obs, meta)
    info = json.loads((OUT / "pfn_predictions.json").read_text(encoding="utf-8"))
    assert sha(PRED) == info["predictions_sha256"], "saved predictions changed"
    z = np.load(PRED, allow_pickle=True)
    assert (z["grcode"] == meta.grcode.to_numpy()).all() and (z["split"] == meta.split.to_numpy()).all()

    y = targets(p0.processed_dir, meta)
    bar = load_bar(cfg)
    pfn = pfn_rows(bar, torch.as_tensor(z["logits"]), y, meta, s)
    base = baseline_rows(meta)
    chk = base[base.method == "mack"].merge(pfn[pfn.method == "pfn"][["vintage", "line", "grcode", "true_reserve_lr"]],
                                            on=["vintage", "line", "grcode"])
    target_diff = float(np.max(np.abs(chk.true_reserve_lr_x - chk.true_reserve_lr_y)))
    assert len(chk) == len(meta) and target_diff < 1e-9, target_diff
    allm = pd.concat([pfn, base], ignore_index=True)
    allm["method_label"] = allm.method.map(LABEL)
    allm.to_csv(OUT / "company_metrics.csv", index=False)

    test = allm.split == "test"
    groups = {"test_all": test}
    groups.update({f"test_{v}": test & (allm.vintage == v) for v in VINTAGES})
    groups.update({f"test_{ln}": test & (allm.line == ln) for ln in LINES})
    groups["validation_all"] = allm.split == "validation"
    sig = significance(allm, groups)
    sig.to_csv(OUT / "significance.csv", index=False)

    order = list(LABEL)
    def tab(df, by):
        t = summarise(df, by + ["method"])
        t["_o"] = t.method.map(order.index)
        t = t.sort_values(by + ["_o"]).drop(columns="_o")
        t["method"] = t.method.map(LABEL)
        return t
    tables = {
        "test_all": tab(allm[test], []),
        "test_vintage": tab(allm[test], ["vintage"]),
        "test_line": tab(allm[test], ["line"]),
        "test_r3": tab(allm[test], ["stratum"]),
        "validation_all": tab(allm[~test], []),
    }
    for k, t in tables.items():
        t.to_csv(OUT / f"table_{k}.csv", index=False)
    head = sig[(sig.group == "test_all")][["model", "loss", "baseline", "n", "mean_model", "mean_baseline",
                                           "share_model_better", "p_wilcoxon", "p_dm", "p_wilcoxon_holm", "p_dm_holm"]]
    md = ["# Phase 4 测试集主结果（自动生成）", "",
          f"- 冻结模型：`{info['checkpoint']}`（SHA-256 `{info['checkpoint_sha256'][:12]}…`）；预测文件 SHA-256 `{info['predictions_sha256'][:12]}…`",
          f"- R8 系数 s = {s}；点估计为预测中位数（R7）；测试集 {int((meta.split == 'test').sum())} 个三角形，验证集 {int((meta.split == 'validation').sum())} 个",
          f"- 目标值与 Phase 1 一致（最大差异 {target_diff:.1e}）；R4 处理的 CSR 三角形：{int(((base.method == 'bayes_csr_r4') & (base.status == 'failed_r4')).sum())} 个",
          "- 指标在 r_total 上计算；pinball 为 8 个分位水平（四个中心区间端点）的平均。", ""]
    titles = {"test_all": "测试集全部", "test_vintage": "测试集 × 数据期", "test_line": "测试集 × 险种",
              "test_r3": "测试集 × R3 分层", "validation_all": "验证集（R8 在此拟合，样本内）"}
    for k, t in tables.items():
        md += [f"## {titles[k]}", "", md_table(t), ""]
    md += ["## 显著性检验（测试集全部，逐三角形配对）", "", md_table(head), ""]
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:8]))
    print(md_table(tables["test_all"]))


if __name__ == "__main__":
    main()
