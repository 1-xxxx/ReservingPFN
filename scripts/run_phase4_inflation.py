"""Phase 4 boundary condition 2b: semi-synthetic calendar-year inflation step (docs/phase4_plan.md).

From the latest diagonal (calendar year 10) on, every incremental amount (paid, incurred and bulk, including
the unobserved future increments) is multiplied by f. Hence the latest observed cumulative cells change by
(f - 1) x their latest increment and the true reserve becomes f x the true reserve. Every method then predicts
again from the injected upper triangle. Peers (validation companies) used by BF and DeepTriangle stay
unchanged, as in Phase 1. Bayes CSR runs only on the lines given by --csr-lines (time budget, plan).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_pfn_validation import inputs, metrics_rows  # noqa: E402
from scripts.run_phase1 import _worker_init  # noqa: E402
from scripts.train_pfn import load_bar  # noqa: E402
from src.data.pipeline import Phase0Config, load_targets, observed_triangles  # noqa: E402
from src.data.schedule_p import LATEST_LAG, LINES, ObservedTriangle  # noqa: E402
from src.eval.calibration import ScaledBar  # noqa: E402
from src.eval.metrics import company_metrics  # noqa: E402
from src.model.reserving_pfn import PFNConfig, ReservingPFN  # noqa: E402

CKPT = ROOT / "runs/phase3_3b_20261215T175720Z/best.pt"
FACTORS = (1.05, 1.10)


def inject(o: ObservedTriangle, f: float) -> ObservedTriangle:
    arrs = {}
    for name in ("paid_cum", "incurred_total", "bulk"):
        a = np.array(getattr(o, name), dtype=np.float64)
        for i in range(10):
            j = LATEST_LAG[i] - 1
            if not np.isfinite(a[i, j]):
                continue
            prev = a[i, j - 1] if j > 0 and np.isfinite(a[i, j - 1]) else 0.0
            a[i, j] = prev + f * (a[i, j] - prev)
        arrs[name] = a
    return ObservedTriangle(o.vintage, o.line, o.grcode, np.array(o.ep_net), **arrs)


def per_company(o, cfg, seed, bf_priors, with_csr):
    from scripts.run_phase1 import _build_per_company

    methods = _build_per_company(cfg, seed, bf_priors)
    names = ["mack", "odp_bootstrap", "bf"] + (["bayes_csr"] if with_csr else [])
    return [methods[n].predict(o) for n in names]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csr-lines", nargs="*", default=["comauto", "wkcomp"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="smoke: validation companies only, this many per vintage")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "configs/phase1_baselines.yaml").read_text(encoding="utf-8"))
    pcfg = yaml.safe_load((ROOT / "configs/phase3_pfn.yaml").read_text(encoding="utf-8"))
    s = float(yaml.safe_load((ROOT / "configs/phase4_r8.yaml").read_text(encoding="utf-8"))["s"])
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    seed = int(cfg["seed"])
    smoke = args.limit > 0
    eval_split = "validation" if smoke else "test"  # R2: smoke runs never touch test companies
    out_dir = ROOT / ("runs/phase4_inflation_smoke" if smoke else "reports/phase4")
    out_dir.mkdir(parents=True, exist_ok=True)

    from src.baselines.bf import fit_bf_prior
    from src.baselines.deep_triangle import DeepTriangle, DeepTriangleConfig
    from src.utils.device import select_device

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = ReservingPFN(PFNConfig.from_dict(ck["model_cfg"]))
    model.load_state_dict(ck["model"])
    model.eval()
    bar = load_bar(pcfg)

    rows = []
    t0 = time.time()
    for vintage in cfg["vintages"]:
        observed, peers = [], []
        for line in LINES:
            obs, split = observed_triangles(p0.processed_dir, vintage, line)
            t = load_targets(p0.processed_dir, vintage, line)
            pos = {int(g): n for n, g in enumerate(t["grcode"])}
            for o, sp in zip(obs, split):
                if sp == "validation":
                    peers.append(o)
                if sp == eval_split:
                    n = pos[int(o.grcode)]
                    observed.append((o, float(t["reserve_total"][n]), float(t["reserve_total_lr"][n])))
        if smoke:
            observed = observed[: args.limit]
        bf_priors = {line: fit_bf_prior(peers, line) for line in LINES}
        dt_cfg = DeepTriangleConfig(**cfg["methods"]["deep_triangle"], incurred_definition=p0.incurred_definition)
        dt = DeepTriangle(dt_cfg, select_device("cpu"), seed=seed).fit(peers)
        for f in FACTORS:
            inj = [(inject(o, f), f * y, f * ylr) for o, y, ylr in observed]
            tasks = {}
            with cf.ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
                for o, y, ylr in inj:
                    tasks[pool.submit(per_company, o, cfg, seed, bf_priors, o.line in args.csr_lines)] = (o, y, ylr)
                for k, fut in enumerate(cf.as_completed(tasks), 1):
                    o, y, ylr = tasks[fut]
                    ep = float(np.nansum(o.ep_net))
                    for p in fut.result() + [dt.predict(o)]:
                        r = company_metrics(p.point, p.total_samples, y, ep)
                        rows.append({"vintage": vintage, "line": o.line, "grcode": int(o.grcode), "f": f,
                                     "method": p.method, "status": p.status, **r})
                    if k % 50 == 0:
                        print(f"{vintage} f={f}: {k}/{len(tasks)} ({time.time() - t0:.0f} s)", flush=True)
            # ReservingPFN, raw and R8
            tok, rel = inputs([o for o, _, _ in inj])
            with torch.no_grad():
                logits = torch.cat([model(tok[k:k + 256], rel[k:k + 256]) for k in range(0, len(tok), 256)])
            ylr = np.array([v for _, _, v in inj])
            for name, b in [("pfn", bar), ("pfn_r8", ScaledBar(bar, s))]:
                for (o, _, _), r in zip(inj, metrics_rows(b, logits, ylr, "median")):
                    rows.append({"vintage": vintage, "line": o.line, "grcode": int(o.grcode), "f": f,
                                 "method": name, "status": "ok", **r})
            pd.DataFrame(rows).to_csv(out_dir / "boundary2_inflation_company_metrics.csv", index=False)
    (out_dir / "boundary2_inflation_meta.json").write_text(json.dumps(
        {"factors": FACTORS, "csr_lines": args.csr_lines, "seconds": time.time() - t0, "split": eval_split}, indent=2),
        encoding="utf-8")
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
