"""Post hoc benchmark A2: Meyers (2015) correlated chain ladder on case incurred (docs/paper_benchmarks_plan.md §4).

Modes
  --validation --prior P   development run on the 135 validation triangles only (rule R2, asserted): fits CCL with
                           prior P, then reads the validation targets and reports both reserve versions and the
                           prior-fallback trigger. Output in runs/paper_a2_ccl_validation_<P>/.
  --select                 from the validation run(s): applies the plan's rules and writes the ccl section of
                           configs/paper_benchmarks.yaml (prior, primary version, k_line).
  --official               fits all 885 triangles once with the selected prior, saves the draws and their SHA-256
                           (reports/paper_benchmarks/a2_ccl_predictions.npz/.json) BEFORE reading any target, refuses
                           to overwrite, then scores.
  --rescore                scores the committed prediction file again (checks its SHA-256).
  --smoke                  three validation triangles with short chains (R2), output in runs/paper_a2_ccl_smoke/.
Scoring writes reports/paper_benchmarks/a2_company_metrics.csv (methods ccl_a, ccl_b; both folds).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.paper_benchmarks_common import (  # noqa: E402
    OUT, load, load_checked, read_config, read_targets, save_once, score, select, write_config_section)
from src.baselines.ccl import PRIORS, CorrelatedChainLadder, reserve_draws_lr  # noqa: E402
from src.data.schedule_p import incurred_cum  # noqa: E402

SEED = 20261282
PRED = OUT / "a2_ccl_predictions.npz"
METRICS = OUT / "a2_company_metrics.csv"
EXPLODE_LR = 10.0  # plan §4 rule 1: predictive mean of r_total above 10 (reserve > 10 x total premium)
SETTINGS = dict(n_chains=4, n_warmup=1000, n_draws=1000, max_depth=10, target_accept=0.95, rhat_max=1.05,
                max_divergent_frac=0.01, seed=SEED)


def k_by_line(obs: list, meta: pd.DataFrame) -> dict[str, float]:
    """Version (b) factor: median over validation triangles of each line (both data periods) of
    Paid_{1,10} / C^inc_{1,10}, accident year 1 at lag 10 (in the observed upper triangle); both cells positive."""
    ratios: dict[str, list[float]] = {}
    for o, s in zip(obs, meta.split):
        if s != "validation":
            continue
        p, c = float(o.paid_cum[0, 9]), float(incurred_cum(o, "case")[0, 9])
        if np.isfinite(p) and np.isfinite(c) and p > 0 and c > 0:
            ratios.setdefault(o.line, []).append(p / c)
    return {ln: float(np.median(v)) for ln, v in sorted(ratios.items())}


_MODEL: CorrelatedChainLadder | None = None


def _init(kwargs: dict) -> None:
    global _MODEL
    _MODEL = CorrelatedChainLadder(**kwargs)


def _fit(args):
    k, o = args
    return k, _MODEL.fit(o)


def fit_all(obs: list, kwargs: dict, workers: int, progress: Path) -> list[dict]:
    progress.parent.mkdir(parents=True, exist_ok=True)
    res: list[dict | None] = [None] * len(obs)
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(kwargs,)) as pool:
        for n, (k, r) in enumerate(pool.imap_unordered(_fit, list(enumerate(obs))), start=1):
            res[k] = r
            el = time.time() - t0
            progress.write_text(f"{n}/{len(obs)} triangles; {el / 60:.1f} min elapsed; {n / el * 60:.1f} per min; "
                                f"ETA {(len(obs) - n) / max(n / el, 1e-9) / 60:.1f} min; "
                                f"failed {sum(x is not None and x['status'] == 'failed' for x in res)}; "
                                f"warning {sum(x is not None and x['status'] == 'warning' for x in res)}\n",
                                encoding="utf-8")
    return res  # type: ignore[return-value]


def pack(res: list[dict], meta: pd.DataFrame) -> dict:
    return {"u_lr": np.stack([r["u_lr"] for r in res]).astype(np.float32),
            "lat_lr": np.array([r["lat_lr"] for r in res]), "cl_lr": np.array([r["cl_lr"] for r in res]),
            "status": np.array([r["status"] for r in res]), "note": np.array([r["note"] for r in res]),
            "rhat": np.array([r["rhat"] for r in res]), "ess": np.array([r["ess"] for r in res]),
            "n_divergent": np.array([r["n_divergent"] for r in res]),
            "n_max_depth": np.array([r["n_max_depth"] for r in res]),
            "seconds": np.array([r["seconds"] for r in res]),
            "vintage": meta.vintage.to_numpy().astype(str), "line": meta.line.to_numpy().astype(str),
            "grcode": meta.grcode.to_numpy(), "split": meta.split.to_numpy().astype(str)}


def score_both(z: dict, meta: pd.DataFrame, k_line: dict[str, float]) -> pd.DataFrame:
    assert (z["grcode"] == meta.grcode.to_numpy()).all() and (z["line"] == meta.line.to_numpy()).all()
    y = read_targets(meta)
    out = []
    for ver in ("a", "b"):
        draws, point = [], np.empty(len(meta))
        for k in range(len(meta)):
            if z["status"][k] == "failed":
                x = np.array([z["cl_lr"][k]])
            else:
                x = reserve_draws_lr(z["u_lr"][k], float(z["lat_lr"][k]), 1.0 if ver == "a" else k_line[meta.line[k]])
            draws.append(x)
            point[k] = x.mean()
        df = score(meta, draws, point, y, f"ccl_{ver}", status=list(z["status"]), note=list(z["note"]))
        df["seconds"] = z["seconds"]
        df["rhat"] = z["rhat"]
        df["n_divergent"] = z["n_divergent"]
        out.append(df)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--validation", action="store_true")
    g.add_argument("--select", action="store_true")
    g.add_argument("--official", action="store_true")
    g.add_argument("--rescore", action="store_true")
    g.add_argument("--smoke", action="store_true")
    ap.add_argument("--prior", choices=PRIORS, default="monograph")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    obs, meta = load()
    k_line = k_by_line(obs, meta)

    if args.smoke or args.validation:
        o, m = select(obs, meta, validation_only=True)
        kw = dict(SETTINGS, prior=args.prior)
        run = ROOT / ("runs/paper_a2_ccl_smoke" if args.smoke else f"runs/paper_a2_ccl_validation_{args.prior}")
        if args.smoke:
            o, m = o[:3], m.iloc[:3].reset_index(drop=True)
            kw.update(n_warmup=150, n_draws=100)
        t0 = time.time()
        res = fit_all(o, kw, args.workers, run / "progress.txt")
        z = pack(res, m)
        run.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(run / "predictions.npz", **z)
        met = score_both(z, m, k_line)  # validation targets only (R2 asserted in select)
        met.to_csv(run / "company_metrics.csv", index=False)
        pm = met.groupby("method").point_lr
        info = {"prior": args.prior, "n": len(m), "minutes": (time.time() - t0) / 60,
                "failed": int((z["status"] == "failed").sum()), "warning": int((z["status"] == "warning").sum()),
                "crps_mean": met.groupby("method").crps.mean().to_dict(),
                "max_point_lr": pm.max().to_dict(), "nonfinite_point": int((~np.isfinite(met.point_lr)).sum()),
                "exploded": bool((~np.isfinite(met.point_lr)).any() or (met.point_lr > EXPLODE_LR).any()),
                "k_line": k_line}
        (run / "summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(json.dumps(info, indent=2))
        return

    if args.select:
        runs = {p: ROOT / f"runs/paper_a2_ccl_validation_{p}/summary.json" for p in PRIORS}
        mono = json.loads(runs["monograph"].read_text(encoding="utf-8"))
        prior = "hierarchical" if mono["exploded"] else "monograph"
        chosen = json.loads(runs[prior].read_text(encoding="utf-8"))
        crps = chosen["crps_mean"]
        version = "a" if crps["ccl_a"] <= crps["ccl_b"] else "b"
        rows = []
        for p, f in runs.items():
            if f.exists():
                s = json.loads(f.read_text(encoding="utf-8"))
                rows.append({"prior": p, "n": s["n"], "failed": s["failed"], "warning": s["warning"],
                             "minutes": s["minutes"], "crps_mean_a": s["crps_mean"]["ccl_a"],
                             "crps_mean_b": s["crps_mean"]["ccl_b"], "max_point_lr_a": s["max_point_lr"]["ccl_a"],
                             "exploded": s["exploded"], "selected": p == prior})
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(OUT / "a2_validation_selection.csv", index=False)
        write_config_section("ccl", {"prior": prior, "prior_rule": "monograph unless a validation triangle has a "
                                     f"non-finite predictive mean or one above {EXPLODE_LR} (plan §4)",
                                     "monograph_exploded": mono["exploded"],
                                     "monograph_max_point_lr": mono["max_point_lr"],
                                     "validation_crps_mean": crps, "primary_version": version,
                                     "k_line": k_line, "settings": SETTINGS})
        print("ccl:", prior, version, crps)
        return

    cfg = read_config()["ccl"]
    assert cfg["k_line"] == k_line, "k_line differs from the validation selection"
    if args.official:
        kw = dict(cfg["settings"], prior=cfg["prior"])
        t0 = time.time()
        res = fit_all(obs, kw, args.workers, ROOT / "runs/paper_a2_ccl_official/progress.txt")
        z = pack(res, meta)
        import src.baselines.ccl as ccl_mod
        info = save_once(PRED, {"method": "Correlated chain ladder (Meyers 2015) on case incurred, post hoc A2",
                                "prior": cfg["prior"], "primary_version": cfg["primary_version"], "k_line": k_line,
                                "settings": kw, "n": len(meta), "n_test": int((meta.split == "test").sum()),
                                "minutes": (time.time() - t0) / 60, "workers": args.workers,
                                "machine": platform.platform(), "numpy": np.__version__,
                                "code_sha256": __import__("hashlib").sha256(Path(ccl_mod.__file__).read_bytes()).hexdigest()},
                         **z)
        print("saved predictions before reading targets:", info["predictions_sha256"], f"{info['minutes']:.1f} min")
    z, info = load_checked(PRED)
    met = score_both(z, meta, k_line)
    met.to_csv(METRICS, index=False)
    print(met.groupby(["method", "split"]).agg(n=("crps", "size"), crps=("crps", "mean"), rre=("rre", "mean"),
                                               cover95=("cover_95", "mean")))


if __name__ == "__main__":
    main()
