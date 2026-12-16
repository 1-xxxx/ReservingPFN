"""Phase 4 reviewer item P0-3: Merz-Wuthrich (2010) paid-incurred chain baseline (src/baselines/pic.py).

Added after the test set was opened; reported as a post hoc baseline. --smoke runs validation companies only (R2)
and writes to runs/. The full run scores validation and test once and refuses to overwrite its outputs.
Outputs reports/phase4/pic_company_metrics.csv and pic.md (PIC against ReservingPFN and the other baselines).
"""
from __future__ import annotations

import argparse
import sys
import time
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

SEED = 20261264
KEY = ["vintage", "line", "grcode"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = ROOT / ("runs/phase4_pic_smoke" if args.smoke else "reports/phase4")
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "pic_company_metrics.csv"
    if dest.exists() and not args.smoke:
        raise SystemExit(f"{dest} exists: the PIC baseline is run once on the test set")
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    obs, meta = load_all(p0.processed_dir)
    if args.smoke:
        keep = (meta.split == "validation").to_numpy()
        obs = [o for o, k in zip(obs, keep) if k]
        meta = meta[keep].reset_index(drop=True)
        assert set(meta.split) == {"validation"}
    cm = pd.read_csv(ROOT / "reports/phase4/company_metrics.csv")
    cl = cm[cm.method == "mack"].set_index(KEY).point_lr
    rng = np.random.default_rng(SEED)
    rows = []
    t0 = time.time()
    for k, o in enumerate(obs):
        key = (o.vintage, o.line, int(o.grcode))
        t1 = time.time()
        try:
            r = fit_predict(o, rng=rng)
            point, smp, status, note = r["point"], r["samples"], "ok", f"max predictive log-sd {r['max_log_sd']:.3f}"
        except PICFailure as e:
            point = float(cl.loc[key]) * float(np.sum(o.ep_net))
            smp, status, note = np.array([point]), "failed_pic", str(e)
        rows.append({"k": k, "point": point, "samples": smp, "status": status, "note": note, "seconds": time.time() - t1})
    print(f"PIC fitted on {len(obs)} triangles in {time.time() - t0:.1f} s; failures: {sum(r['status'] != 'ok' for r in rows)}")

    # targets are read only after every prediction above is made
    met = []
    for (v, ln), grp in meta.groupby(["vintage", "line"], sort=False):
        t = load_targets(p0.processed_dir, v, ln)
        pos = {int(g): n for n, g in enumerate(t["grcode"])}
        for k in grp.index:
            r = rows[k]
            y = float(t["reserve_total"][pos[int(meta.at[k, "grcode"])]])
            m = company_metrics(r["point"], r["samples"], y, float(meta.at[k, "ep_total"]))
            met.append({**meta.loc[k].to_dict(), **m, "method": "pic", "status": r["status"], "note": r["note"], "seconds": r["seconds"]})
    pic = pd.DataFrame(met)
    pic.to_csv(dest, index=False)

    both = pd.concat([cm, pic], ignore_index=True)
    both = both[both.split.isin(set(pic.split))]
    tab = both.groupby(["split", "method"], sort=False).agg(
        n=("crps", "size"), rre_mean=("rre", "mean"), rre_median=("rre", "median"), crps_mean=("crps", "mean"),
        crps_median=("crps", "median"), cover_90=("cover_90", "mean"), cover_95=("cover_95", "mean"),
        width_95=("width_95", "mean")).reset_index()
    sig = []
    for split in sorted(set(pic.split)):
        s = both[both.split == split]
        for model in ("pfn", "pfn_r8"):
            for loss in ("crps", "rre"):
                j = s[s.method == model].set_index(KEY)[[loss]].join(s[s.method == "pic"].set_index(KEY)[[loss]], rsuffix="_pic").dropna()
                b = boot((j[loss] - j[f"{loss}_pic"]).to_numpy(), j.index.get_level_values("grcode").to_numpy(), rng)
                sig.append({"split": split, "model": model, "loss": loss, "n": len(j), "mean_model": j[loss].mean(),
                            "mean_pic": j[f"{loss}_pic"].mean(), "share_model_better": float(np.mean(j[loss] < j[f"{loss}_pic"])),
                            "p_wilcoxon": wilcoxon_p(j[loss].to_numpy(), j[f"{loss}_pic"].to_numpy()),
                            "p_dm": diebold_mariano(j[loss].to_numpy(), j[f"{loss}_pic"].to_numpy())[1],
                            "delta_tri": b["delta_tri"], "lo_tri": b["lo_tri"], "hi_tri": b["hi_tri"],
                            "lo_com": b["lo_com"], "hi_com": b["hi_com"]})
    sig = pd.DataFrame(sig)
    sig.to_csv(out / "pic_significance.csv", index=False)
    fails = pic[pic.status != "ok"][KEY + ["split", "note"]]
    md = ["# Merz–Wüthrich 已付–已报案链梯法（PIC）基准（测试集打开后应审稿意见增加，事后分析）", "",
          "- 实现：`src/baselines/pic.py`（对数正态贝叶斯 PIC，方差参数用插入估计，弱先验）。点估计为预测均值，分布为 4000 次抽样。",
          f"- 失败（按 R4 方式退回链梯法点质量）：{len(fails)} 个三角形。", "",
          "## 汇总", "", md_table(tab), "", "## ReservingPFN 对比 PIC（Δ = 模型 − PIC，公司整群 bootstrap 1 万次）", "", md_table(sig), "",
          "## 失败清单", "", md_table(fails) if len(fails) else "无", ""]
    (out / "pic.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
