"""PIC baseline: company-cluster intervals on the successful fits and failure-threshold sensitivity
(post hoc, second-round review of 2026-12-16).

A. On the test triangles where the committed PIC run succeeded (no fallback), ReservingPFN and ReservingPFN-R8 against
   PIC with the GRCODE cluster bootstrap (both weightings), Wilcoxon and DM, overall and by line. Reads only committed
   per-triangle metrics.
B. The registered PIC run falls back to a chain-ladder point mass when the largest predictive sd of a log ultimate
   exceeds 2.0. PIC is refitted on the test triangles with thresholds 1.0, 1.5, 2.0, 3.0, 5.0 and none. Each triangle
   draws from its own random stream, so a triangle's draws do not depend on which other triangles failed; the 2.0 row
   therefore differs from the committed run by sampling noise only, which the output reports.
Outputs reports/phase4/pic_sensitivity.md, pic_ok_significance.csv, pic_threshold_sensitivity.csv.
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
from scripts.run_phase4_test import load_all  # noqa: E402
from src.baselines.pic import PICFailure, fit_predict  # noqa: E402
from src.data.pipeline import Phase0Config, load_targets  # noqa: E402
from src.eval.metrics import company_metrics  # noqa: E402
from src.eval.significance import diebold_mariano, wilcoxon_p  # noqa: E402

OUT = ROOT / "reports/phase4"
KEY = ["vintage", "line", "grcode"]
SEED_BOOT, SEED_FIT = 20261270, 20261271
THRESHOLDS = (1.0, 1.5, 2.0, 3.0, 5.0, np.inf)


def compare(j: pd.DataFrame, a: str, b: str, rng) -> dict:
    d = (j[a] - j[b]).to_numpy()
    bt = boot(d, j.grcode.to_numpy(), rng)
    return {"n": len(j), "n_companies": j.grcode.nunique(), "mean_a": j[a].mean(), "mean_b": j[b].mean(),
            "share_a_better": float(np.mean(j[a] < j[b])), "p_wilcoxon": wilcoxon_p(j[a].to_numpy(), j[b].to_numpy()),
            "p_dm": diebold_mariano(j[a].to_numpy(), j[b].to_numpy())[1], "delta_tri": bt["delta_tri"],
            "lo_tri": bt["lo_tri"], "hi_tri": bt["hi_tri"], "delta_com": bt["delta_com"], "lo_com": bt["lo_com"], "hi_com": bt["hi_com"]}


def main() -> None:
    cm = pd.read_csv(OUT / "company_metrics.csv")
    cm = cm[cm.split == "test"]
    pic = pd.read_csv(OUT / "pic_company_metrics.csv")
    pic = pic[pic.split == "test"]
    rng = np.random.default_rng(SEED_BOOT)

    # ---- A. successful fits only
    rows = []
    ok = pic[pic.status == "ok"].set_index(KEY)
    for model in ("pfn", "pfn_r8"):
        for loss in ("crps", "rre"):
            j = cm[cm.method == model].set_index(KEY)[[loss]].join(ok[[loss]], rsuffix="_pic", how="inner").reset_index()
            for line, g in [("all", j), *j.groupby("line")]:
                rows.append({"subset": "pic_ok", "line": line, "model": model, "loss": loss,
                             **compare(g, loss, f"{loss}_pic", rng)})
    sig = pd.DataFrame(rows)
    sig.to_csv(OUT / "pic_ok_significance.csv", index=False)

    # ---- B. threshold sensitivity (test triangles, refit)
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    obs, meta = load_all(p0.processed_dir)
    keep = (meta.split == "test").to_numpy()
    obs = [o for o, k in zip(obs, keep) if k]
    meta = meta[keep].reset_index(drop=True)
    cl = cm[cm.method == "mack"].set_index(KEY).point_lr
    preds = {}
    for t in THRESHOLDS:
        out = []
        for i, o in enumerate(obs):
            key = (o.vintage, o.line, int(o.grcode))
            try:
                r = fit_predict(o, rng=np.random.default_rng([SEED_FIT, i]), max_log_sd=t)
                out.append((r["point"], r["samples"], "ok"))
            except PICFailure:
                pt = float(cl.loc[key]) * float(np.sum(o.ep_net))
                out.append((pt, np.array([pt]), "failed_pic"))
        preds[t] = out
    # targets are read only after every refit above
    y = np.empty(len(meta))
    for (v, ln), grp in meta.groupby(["vintage", "line"], sort=False):
        tg = load_targets(p0.processed_dir, v, ln)
        pos = {int(g): n for n, g in enumerate(tg["grcode"])}
        for i in grp.index:
            y[i] = float(tg["reserve_total"][pos[int(meta.at[i, "grcode"])]])
    pfn = cm[cm.method == "pfn"].set_index(KEY)
    trows = []
    for t, out in preds.items():
        met = pd.DataFrame([{**meta.loc[i, KEY].to_dict(), **company_metrics(p, s, y[i], float(meta.at[i, "ep_total"])), "status": st}
                            for i, (p, s, st) in enumerate(out)])
        j = pfn[["crps"]].join(met.set_index(KEY)[["crps", "status"]], rsuffix="_pic", how="inner").reset_index()
        c = compare(j, "crps", "crps_pic", rng)
        trows.append({"max_log_sd": "none" if np.isinf(t) else t, "registered": t == 2.0, "n_failed": int((met.status != "ok").sum()),
                      "pic_crps_mean": met.crps.mean(), "pic_crps_median": met.crps.median(),
                      "pic_cover_95": met.cover_95.mean(), "pfn_crps_mean": c["mean_a"], "share_pfn_better": c["share_a_better"],
                      "p_dm": c["p_dm"], "delta_tri": c["delta_tri"], "lo_tri": c["lo_tri"], "hi_tri": c["hi_tri"],
                      "lo_com": c["lo_com"], "hi_com": c["hi_com"]})
    thr = pd.DataFrame(trows)
    thr.to_csv(OUT / "pic_threshold_sensitivity.csv", index=False)
    committed = {"n_failed": int((pic.status != "ok").sum()), "crps_mean": pic.crps.mean(), "crps_median": pic.crps.median()}

    md = ["# PIC：成功拟合子集上的整群区间与退回阈值敏感性（测试集打开后，第二轮审稿意见，post hoc）", "",
          "## A. 只看 PIC 成功拟合的测试集三角形（Δ = 模型 − PIC，公司整群 bootstrap 1 万次）", "",
          md_table(sig.drop(columns=["subset"])), "",
          "## B. 退回阈值敏感性（测试集，重拟合 PIC）", "",
          "- 预登记阈值为 2.0（预测对数最终赔付的最大标准差）；超过阈值或不足 5 个正单元格时，退回链梯法点质量。",
          "- 每个三角形用自己的随机数流，所以阈值 2.0 这一行与提交的 PIC 运行只差抽样噪声："
          f"提交运行失败 {committed['n_failed']} 个，CRPS 均值 {committed['crps_mean']:.4f}，中位数 {committed['crps_median']:.4f}。", "",
          md_table(thr.astype({"max_log_sd": str, "n_failed": str})), ""]
    (OUT / "pic_sensitivity.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
