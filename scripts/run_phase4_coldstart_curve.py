"""Boundary 1, full cold-start curve (post hoc, after the test set was opened; reviewer questions of 2026-12-16).

The extension model (variable-length cold-start version, trained on frozen-prior synthetic data with the latest
k = 3..10 accident years retained) is evaluated with k = 1, 2, 3, 6, 8 and 10 retained years, next to the
committed k = 4 and 5 results. k = 1 and 2 lie outside the training support and are labelled as such (k = 1 is
exploratory). Nothing is retrained and nothing is refitted on test data.

k = 7 and 9 (second-round review, registered in docs/phase4_review_plan.md section 7) are a separate block with their
own prediction file (coldstart_curve_k79_predictions.npz, written once with --add-k79 before any target is read) and
their own random streams, so the rows of the other k do not change.

Calibration variants of the extension model:
- coldstart_pfn: raw;
- coldstart_pfn_r8: s = 1.21 (coldstart_meta.json), fitted on validation triangles truncated to k = 4 and 5 by the
  procedure specified in the cold-start design (docs/phase4_plan.md) before the cold-start evaluation; the value
  itself was computed in the k = 4/5 evaluation run, from validation triangles only (no test outcome used). Reused
  for every k without refitting;
- coldstart_pfn_s143 (post hoc): the main model's R8 factor s = 1.43, fitted on full validation triangles;
- coldstart_pfn_s10 (post hoc): s fitted by the R8 procedure on validation triangles at k = 10 with the extension model.

Comparators as in scripts/run_phase4_coldstart.py: BF and chain ladder with peer tail. For k = 4 and 5 the
committed rows (raw, R8, BF, chain ladder) are reused unchanged. New predictions are saved before any target is
read. Usage: python scripts/run_phase4_coldstart_curve.py [--smoke] [--rescore] [--add-k79]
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

from scripts.eval_pfn_validation import md_table, metrics_rows  # noqa: E402
from scripts.run_phase4_cluster_bootstrap import boot  # noqa: E402
from scripts.run_phase4_coldstart import (comparator_points, load_coldstart_model, peer_factors, predict_k,  # noqa: E402
                                          retained_target, validation_peers)
from scripts.run_phase4_test import load_all  # noqa: E402
from scripts.train_pfn import load_bar  # noqa: E402
from src.baselines.bf import fit_bf_prior  # noqa: E402
from src.data.pipeline import Phase0Config, load_targets  # noqa: E402
from src.data.schedule_p import extract_features  # noqa: E402
from src.eval.calibration import ScaledBar, fit_scale  # noqa: E402
from src.eval.metrics import company_metrics  # noqa: E402
from src.eval.significance import diebold_mariano, holm, wilcoxon_p  # noqa: E402

CKPT = ROOT / "models/reservingpfn_coldstart.pt"
KS_NEW = (1, 2, 3, 6, 8, 10)
KS_79 = (7, 9)
KS_DONE = (4, 5)
SUPPORT = (3, 10)
S_MAIN = 1.43
KEY = ["vintage", "line", "grcode"]
BASELINES = ("coldstart_bf", "coldstart_cl_peer_tail")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="validation companies only (R2), output to runs/")
    ap.add_argument("--rescore", action="store_true", help="predict again, report the deviation, score the committed predictions")
    ap.add_argument("--add-k79", action="store_true", help="predict k = 7, 9 once (the other k are rescored)")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/phase3_pfn.yaml").read_text(encoding="utf-8"))
    bar = load_bar({**cfg, "borders": {**cfg["borders"], "out": cfg["ablations"]["coldstart_5m"]["borders_out"]}})
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    p4 = ROOT / "reports/phase4"
    out = ROOT / ("runs/phase4_coldstart_curve_smoke" if args.smoke else "reports/phase4")
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "coldstart_curve_predictions.npz"
    pred79 = out / "coldstart_curve_k79_predictions.npz"
    if pred_path.exists() and not (args.rescore or args.smoke or args.add_k79):
        raise SystemExit(f"{pred_path} exists: the curve is predicted once (use --rescore)")
    if args.add_k79 and pred79.exists() and not args.smoke:
        raise SystemExit(f"{pred79} exists: k = 7, 9 are predicted once (use --rescore)")
    do79 = args.add_k79 or args.smoke or pred79.exists()

    obs, meta = load_all(p0.processed_dir)
    if args.smoke:
        keep = (meta.split == "validation").to_numpy()
        obs = [o for o, kk in zip(obs, keep) if kk]
        meta = meta[keep].reset_index(drop=True)
        assert set(meta.split) == {"validation"}  # R2
    model, ck = load_coldstart_model(CKPT)
    assert tuple(ck["cold_start"]) == SUPPORT
    s_r8 = float(json.loads((p4 / "coldstart_meta.json").read_text(encoding="utf-8"))["s_own_validation"])

    tok_full = torch.as_tensor(np.stack([extract_features(o) for o in obs]), dtype=torch.float32)
    ep = torch.as_tensor(np.stack([o.ep_net for o in obs]), dtype=torch.float32)
    def block(ks: tuple, path: Path, fresh_run: bool) -> tuple[torch.Tensor, pd.DataFrame]:
        lg = torch.cat([predict_k(model, tok_full, ep, k) for k in ks])
        mk = pd.concat([meta.assign(k=k) for k in ks], ignore_index=True)
        if fresh_run:
            np.savez_compressed(path, logits=lg.numpy(), k=mk.k.to_numpy(), grcode=mk.grcode.to_numpy(),
                                vintage=mk.vintage.to_numpy(), line=mk.line.to_numpy(), split=mk.split.to_numpy())
            print("saved curve predictions before reading targets:", path, flush=True)
        else:
            z = np.load(path, allow_pickle=True)
            assert (z["grcode"] == mk.grcode.to_numpy()).all() and (z["k"] == mk.k.to_numpy()).all()
            print(f"curve {ks}: max |logit - committed| = {float(np.max(np.abs(lg.numpy() - z['logits']))):.2e}", flush=True)
            lg = torch.as_tensor(z["logits"])
        return lg, mk

    logits, meta_k = block(KS_NEW, pred_path, args.smoke or not pred_path.exists())
    n_main = len(meta_k)
    if do79:
        lg79, mk79 = block(KS_79, pred79, args.smoke or args.add_k79)
        logits = torch.cat([logits, lg79])
        meta_k = pd.concat([meta_k, mk79], ignore_index=True)
    blocks = [(np.arange(n_main), 20261254)] + ([(np.arange(n_main, len(meta_k)), 20261255)] if do79 else [])

    # committed k = 4, 5 logits (for the post hoc calibration variants only)
    if not args.smoke:
        z45 = np.load(p4 / "coldstart_predictions.npz", allow_pickle=True)
        meta45 = pd.DataFrame({"vintage": z45["vintage"].astype(str), "line": z45["line"].astype(str),
                               "grcode": z45["grcode"].astype(int), "split": z45["split"].astype(str), "k": z45["k"].astype(int)})
        right = meta[KEY + ["split"]].astype({"vintage": str, "line": str, "grcode": int, "split": str}).reset_index()
        meta45 = meta45.merge(right, on=KEY + ["split"], how="left", validate="many_to_one")
        assert meta45["index"].notna().all() and len(meta45) == len(z45["k"])
        meta45["index"] = meta45["index"].astype(int)
        logits45 = torch.as_tensor(z45["logits"])
    # targets
    tcache = {}

    def target(i_obs: int, k: int) -> float:
        v, ln, g = meta.at[i_obs, "vintage"], meta.at[i_obs, "line"], int(meta.at[i_obs, "grcode"])
        if (v, ln) not in tcache:
            t = load_targets(p0.processed_dir, v, ln)
            tcache[(v, ln)] = (t, {int(c): n for n, c in enumerate(t["grcode"])})
        t, pos = tcache[(v, ln)]
        return retained_target(t["reserve"][pos[g]], obs[i_obs].ep_net, k)

    n_obs = len(obs)
    y = np.array([target(i % n_obs, int(meta_k.at[i, "k"])) for i in meta_k.index])
    val = (meta_k.split == "validation").to_numpy()
    k10 = (meta_k.k == 10).to_numpy()
    s10, _ = fit_scale(bar, logits[val & k10], y[val & k10])

    variants = [("coldstart_pfn", None), ("coldstart_pfn_r8", s_r8), ("coldstart_pfn_s143", S_MAIN), ("coldstart_pfn_s10", s10)]
    rows = []
    for name, s in variants:
        b = bar if s is None else ScaledBar(bar, s)
        rows.append(pd.concat([meta_k, pd.DataFrame(metrics_rows(b, logits, y, "median"))], axis=1).assign(method=name))
        if not args.smoke and name in ("coldstart_pfn_s143", "coldstart_pfn_s10"):
            y45 = np.array([target(int(meta45.at[i, "index"]), int(meta45.at[i, "k"])) for i in meta45.index])
            m45 = meta45.drop(columns="index")
            rows.append(pd.concat([m45, pd.DataFrame(metrics_rows(b, logits45, y45, "median"))], axis=1).assign(method=name))

    base = []
    for idx, seed in blocks:  # one random stream per block: adding k = 7, 9 leaves the other rows unchanged
        rng = np.random.default_rng(seed)
        mb = meta_k.loc[idx]
        for v in meta_k.vintage.unique():
            for ln in meta_k.line.unique():
                lp = validation_peers(obs, meta, v, ln)
                pf, prior = peer_factors(lp), fit_bf_prior(lp, ln)
                for i in mb.index[(mb.vintage == v) & (mb.line == ln)]:
                    o, k = obs[i % n_obs], int(meta_k.at[i, "k"])
                    c = comparator_points(o, k, pf, prior)
                    bf_s = prior.elr * np.exp(prior.log_sd * rng.standard_normal(4000)) * c["bf_exposure"]
                    yy = y[i] * c["ep_k"]
                    for name, pt, smp in [("coldstart_cl_peer_tail", c["cl"], np.array([c["cl"]])), ("coldstart_bf", c["bf"], bf_s)]:
                        base.append({**meta_k.loc[i].to_dict(), **company_metrics(pt, smp, yy, c["ep_k"]), "method": name,
                                     "own_factors": c["own_factors"]})
    parts = rows + [pd.DataFrame(base)]
    if not args.smoke:
        parts.append(pd.read_csv(p4 / "coldstart_company_metrics.csv"))  # committed k = 4, 5 rows
    allm = pd.concat(parts, ignore_index=True)
    allm["in_training_support"] = allm.k.between(*SUPPORT)
    allm = allm.sort_values(["k", "method", "split"], kind="stable")
    allm.to_csv(out / "coldstart_curve_company_metrics.csv", index=False)
    t = allm.groupby(["split", "k", "method"], sort=True).agg(
        n=("crps", "size"), rre_mean=("rre", "mean"), rre_median=("rre", "median"), bias=("error", "mean"),
        crps_mean=("crps", "mean"), crps_median=("crps", "median"), cover_90=("cover_90", "mean"),
        cover_95=("cover_95", "mean"), width_95=("width_95", "mean")).reset_index()
    t["in_training_support"] = t.k.between(*SUPPORT)
    t.to_csv(out / "table_coldstart_curve.csv", index=False)

    # paired tests on the test set for the new k (k = 4, 5: reports/phase4/coldstart_significance.csv)
    sig = []
    if not args.smoke:
        groups = [(KS_NEW, 20261266)] + ([(KS_79, 20261267)] if do79 else [])
        for ks_b, seed_b in groups:
            rng_b = np.random.default_rng(seed_b)
            d = allm[(allm.split == "test") & allm.k.isin(ks_b)]
            for k, g in d.groupby("k"):
                for loss in ("crps", "rre"):
                    w = g.pivot_table(index=KEY, columns="method", values=loss)
                    for a in ("coldstart_pfn", "coldstart_pfn_r8"):
                        fam = []
                        for b in BASELINES:
                            j = w[[a, b]].dropna()
                            r = boot((j[a] - j[b]).to_numpy(), j.index.get_level_values("grcode").to_numpy(), rng_b)
                            fam.append({"k": k, "in_training_support": SUPPORT[0] <= k <= SUPPORT[1], "loss": loss, "model": a,
                                        "baseline": b, "n": len(j), "n_companies": j.index.get_level_values("grcode").nunique(),
                                        "mean_model": j[a].mean(), "mean_baseline": j[b].mean(),
                                        "share_model_better": float(np.mean(j[a] < j[b])),
                                        "p_wilcoxon": wilcoxon_p(j[a].to_numpy(), j[b].to_numpy()),
                                        "p_dm": diebold_mariano(j[a].to_numpy(), j[b].to_numpy())[1], **r})
                        for key in ("p_wilcoxon", "p_dm"):
                            for row, ph in zip(fam, holm(np.array([f[key] for f in fam]))):
                                row[key + "_holm"] = ph
                        sig += fam
        pd.DataFrame(sig).to_csv(out / "coldstart_curve_significance.csv", index=False)

    info = {"checkpoint": CKPT.relative_to(ROOT).as_posix(), "training_support": list(SUPPORT), "ks_new": list(KS_NEW),
            "ks_79": list(KS_79) if do79 else [],
            "s_r8_reused": s_r8, "s_main_r8": S_MAIN, "s_fitted_validation_k10": s10}
    (out / "coldstart_curve_meta.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    show = t[t.split == "test"] if not args.smoke else t
    md = ["# 边界 1 完整冷启动曲线（扩展模型，变长冷启动版；测试集打开后应审稿意见增加，post hoc）", "",
          f"- 扩展模型训练时保留的事故年数 k 在 {SUPPORT[0]}–{SUPPORT[1]} 之间；k = 1、2 超出训练范围（k = 1 只作探索）。",
          f"- coldstart_pfn_r8：s = {s_r8}（按冷启动评测前提交的设计所规定的程序，在 k = 4、5 评测运行中只用验证集截断三角形拟合，未使用测试真值），所有 k 原样沿用，不重新拟合。",
          f"- coldstart_pfn_s143（post hoc）：主模型的 R8 系数 1.43；coldstart_pfn_s10（post hoc）：扩展模型在 k = 10 的验证集三角形上按 R8 程序拟合，s = {s10}。",
          "- k = 4、5 的原版、R8、BF、链梯法行沿用已提交结果；只有 s143 与 s10 两个变体是新算的。", "",
          md_table(show), ""]
    if sig:
        md += ["## 配对检验（测试集；Δ = 扩展模型 − 基准，公司整群 bootstrap 1 万次；Holm 族为同一 k、损失、模型下的 2 个基准）", "",
               md_table(pd.DataFrame(sig)[["k", "in_training_support", "loss", "model", "baseline", "n", "n_companies",
                                           "mean_model", "mean_baseline", "share_model_better", "p_wilcoxon", "p_dm",
                                           "p_dm_holm", "delta_tri", "lo_tri", "hi_tri", "delta_com", "lo_com", "hi_com"]]), ""]
    (out / "coldstart_curve.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:8]))


if __name__ == "__main__":
    main()
