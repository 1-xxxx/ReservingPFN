"""Rule R8: fit the widening factor s on the 135 validation triangles (docs/preregistration.md R8).

Reads only the frozen 3B predictions for validation companies and their targets from
reports/phase3b_company_metrics.csv (validation rows only). No test-fold data is read.
Writes configs/phase4_r8.yaml.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_pfn import load_bar  # noqa: E402
from src.eval.calibration import S_GRID, ScaledBar, fit_scale  # noqa: E402

PRED = ROOT / "runs/phase3b_eval_20261215T222712Z/predictions.npz"


def main() -> None:
    cfg = yaml.safe_load(open(ROOT / "configs/phase3_pfn.yaml", encoding="utf-8"))
    bar = load_bar(cfg)
    z = np.load(PRED, allow_pickle=True)
    c = pd.read_csv(ROOT / "reports/phase3b_company_metrics.csv")
    c = c[(c.method == "reserving_pfn_3b")]
    assert set(c.split) == {"validation"} and len(c) == 135
    key = pd.DataFrame({"vintage": z["vintage"], "line": z["line"], "grcode": z["grcode"]})
    y = key.merge(c[["vintage", "line", "grcode", "true_reserve_lr"]], how="left").true_reserve_lr.to_numpy()
    assert np.isfinite(y).all()
    logits = torch.as_tensor(z["logits"])
    s, scores = fit_scale(bar, logits, y)
    yt = torch.as_tensor(y, dtype=torch.float32).view(-1, 1).expand(-1, logits.shape[1]).contiguous()
    cover = {}
    for name, b in [("raw", bar), ("r8", ScaledBar(bar, s))]:
        lo = b.quantile(logits, 0.025)[:, -1].numpy()
        hi = b.quantile(logits, 0.975)[:, -1].numpy()
        cover[name] = float(np.mean((lo <= y) & (y <= hi)))
    out = {
        "rule": "R8",
        "s": s,
        "objective": "mean CRPS of r_total, 135 validation triangles",
        "grid": [float(S_GRID[0]), float(S_GRID[-1]), 0.01],
        "crps_raw": float(scores[np.where(S_GRID == 1.0)[0][0]]),
        "crps_at_s": float(scores.min()),
        "cover95_raw_in_sample": cover["raw"],
        "cover95_r8_in_sample": cover["r8"],
        "predictions_sha256": hashlib.sha256(PRED.read_bytes()).hexdigest(),
    }
    (ROOT / "configs/phase4_r8.yaml").write_text(
        "# Rule R8 (docs/preregistration.md), fitted on validation companies only before the test fold was opened.\n"
        + yaml.safe_dump(out, sort_keys=False), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
