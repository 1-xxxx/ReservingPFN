# Usage: python scripts/diag_sanity_claim_type.py <run>/best.pt reports/phase3b_sanity_claim_type.csv
"""Diagnostic (post hoc, after the R7 sanity check failed): same bump, two claim types.
A = settled large claim (paid and incurred both + f*EP_8); B = open large claim (incurred only, case reserve + f*EP_8)."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch, yaml
from scripts.eval_pfn_validation import load_validation, inputs
from scripts.train_pfn import load_bar
from src.model.reserving_pfn import PFNConfig, ReservingPFN, QUERY_AY
from src.data.schedule_p import LATEST_LAG
from src.data.schedule_p import ObservedTriangle
cfg = yaml.safe_load(open("configs/phase3_pfn.yaml", encoding="utf-8")); bar = load_bar(cfg)
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
m = ReservingPFN(PFNConfig.from_dict(ck["model_cfg"])); m.load_state_dict(ck["model"]); m.eval()
obs, meta = load_validation(__import__("pathlib").Path("data/processed"))
ay = 8; i, j = ay - 1, LATEST_LAG[ay - 1] - 1; q = QUERY_AY.index(i)
fr = [0, .05, .1, .2, .3, .4, .5]; rows = []
for k in [k for k in range(len(obs)) if meta.loc[k, "line"] == "comauto"]:
    o = obs[k]
    for kind in "AB":
        vs = []
        for f in fr:
            p, inc = o.paid_cum.copy(), o.incurred_total.copy()
            inc[i, j] += f * o.ep_net[i]
            if kind == "A": p[i, j] += f * o.ep_net[i]
            vs.append(ObservedTriangle(o.vintage, o.line, o.grcode, o.ep_net, p, inc, o.bulk))
        with torch.no_grad(): lg = m(*inputs(vs))
        mean, med, v95 = bar.mean(lg).numpy(), bar.quantile(lg, 0.5).numpy(), bar.quantile(lg, 0.95).numpy()
        for n, f in enumerate(fr):
            rows.append(dict(grcode=o.grcode, vintage=o.vintage, kind=kind, f=f, mean_ay=mean[n, q], median_ay=med[n, q], var95_ay=v95[n, q], mean_total=mean[n, -1], var95_total=v95[n, -1]))
d = pd.DataFrame(rows); d.to_csv(sys.argv[2], index=False)
for kind, g in d.groupby("kind"):
    print("variant", kind); print(g.groupby("f")[["mean_ay", "median_ay", "var95_ay", "mean_total", "var95_total"]].median().round(4).to_string())
    for c in ["mean_ay", "var95_ay", "mean_total", "var95_total"]:
        ok = g.sort_values("f").groupby(["vintage", "grcode"])[c].apply(lambda s: bool(s.iloc[-1] > s.iloc[0] and np.all(np.diff(s.to_numpy()) >= -0.01)))
        print(f"  R7 {c}: {int(ok.sum())}/{len(ok)}")
