"""Phase 4 ablations: score every ablation model on validation and test triangles (docs/phase4_plan.md).

Models are never selected on these results. For each model: raw zero-shot metrics on r_total, and the same
model after its own R8 widening factor fitted on the 135 validation triangles (rule R8 procedure).
Usage: python scripts/run_phase4_ablations_eval.py --runs runs/phase4_ablation_* runs/phase3_3b_...
       python scripts/run_phase4_ablations_eval.py --retable
--retable needs no checkpoint: it rebuilds table_ablations.csv and ablations.md from the committed per-triangle
metrics (ablations_company_metrics.csv, ablations_models.csv), so scripts/reproduce_paper.py can check them.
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

from scripts.eval_pfn_validation import inputs, md_table, metrics_rows  # noqa: E402
from scripts.run_phase4_test import load_all, targets  # noqa: E402
from scripts.train_pfn import load_bar, paid_only_tokens  # noqa: E402
from src.data.pipeline import Phase0Config  # noqa: E402
from src.eval.calibration import ScaledBar, fit_scale  # noqa: E402
from src.model.reserving_pfn import build_model, PFNConfig, ReservingPFN  # noqa: E402

OUT = ROOT / "reports/phase4"


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--retable", action="store_true",
                    help="rebuild table_ablations.csv and ablations.md from the committed metrics (no checkpoints)")
    ap.add_argument("--smoke", action="store_true", help="validation companies only (R2), output to runs/")
    ap.add_argument("--append", action="store_true",
                    help="keep the committed rows of models not named in --runs and add or replace the named ones")
    args = ap.parse_args()
    if args.retable:
        write_tables(pd.read_csv(OUT / "ablations_company_metrics.csv", low_memory=False),
                     pd.read_csv(OUT / "ablations_models.csv"))
        return
    if not args.runs:
        ap.error("--runs is required unless --retable is given")
    if args.smoke:
        OUT = ROOT / "runs/phase4_ablations_smoke"
        OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(ROOT / "configs/phase3_pfn.yaml", encoding="utf-8"))
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    obs, meta = load_all(p0.processed_dir)
    if args.smoke:
        keep = (meta.split == "validation").to_numpy()
        obs = [o for o, k in zip(obs, keep) if k]
        meta = meta[keep].reset_index(drop=True)
        assert set(meta.split) == {"validation"}
    y = targets(p0.processed_dir, meta)
    bar = load_bar(cfg)
    tok0, rel = inputs(obs)
    val = (meta.split == "validation").to_numpy()
    rows, info = [], []
    for run in map(Path, args.runs):
        ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        name = ck.get("ablation") or "full_5m_main"
        paid_only = bool(ck.get("paid_only", False))
        model = build_model(PFNConfig.from_dict(ck["model_cfg"]))
        model.load_state_dict(ck["model"])
        model.eval()
        tok = paid_only_tokens(tok0) if paid_only else tok0
        with torch.no_grad():
            logits = torch.cat([model(tok[k:k + 256], rel[k:k + 256]) for k in range(0, len(tok), 256)])
        s, _ = fit_scale(bar, logits[val], y[val])
        for variant, b in [("raw", bar), ("r8_own", ScaledBar(bar, s))]:
            df = pd.concat([meta.reset_index(drop=True), pd.DataFrame(metrics_rows(b, logits, y, "median"))], axis=1)
            rows.append(df.assign(model=name, variant=variant))
        info.append({"model": name, "run": run.as_posix(), "triangles": ck["triangles"], "step": ck["step"],
                     "synthetic_val_loss": ck["val"]["val_loss"], "paid_only": paid_only, "s_own": s})
        print(info[-1], flush=True)
    allm = pd.concat(rows, ignore_index=True)
    inf = pd.DataFrame(info)
    if args.append:
        old = pd.read_csv(OUT / "ablations_company_metrics.csv", low_memory=False)
        old_inf = pd.read_csv(OUT / "ablations_models.csv")
        allm = pd.concat([old[~old.model.isin(inf.model)], allm], ignore_index=True)
        inf = pd.concat([old_inf[~old_inf.model.isin(inf.model)], inf], ignore_index=True)
    allm.to_csv(OUT / "ablations_company_metrics.csv", index=False)
    inf.to_csv(OUT / "ablations_models.csv", index=False)
    write_tables(allm, inf)
    print(json.dumps(info, indent=1))


def write_tables(allm: pd.DataFrame, inf: pd.DataFrame) -> None:
    """Summary table per split, model and variant (the same code for a fresh evaluation and for --retable)."""
    t = allm.groupby(["split", "model", "variant"], sort=False).agg(
        n=("crps", "size"), rre_median=("rre", "median"), rre_mean=("rre", "mean"), crps_mean=("crps", "mean"),
        crps_median=("crps", "median"), cover_90=("cover_90", "mean"), cover_95=("cover_95", "mean"),
        width_95=("width_95", "mean")).reset_index()
    t = t.merge(inf[["model", "triangles", "s_own"]], on="model")
    t.to_csv(OUT / "table_ablations.csv", index=False)
    md = ["# Phase 4 消融实验（自动生成）", "", "模型说明见 docs/phase4_plan.md。r8_own：每个模型在验证集上按 R8 程序拟合自己的放宽系数。", "",
          md_table(inf), "", md_table(t), ""]
    (OUT / "ablations.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
