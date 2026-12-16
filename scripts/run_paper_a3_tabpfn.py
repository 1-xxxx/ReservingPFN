"""Post hoc benchmark A3: generic TabPFN v2 regressor, zero-shot (docs/paper_benchmarks_plan.md §5).

Runs in the separate environment of requirements/benchmarks.txt (tabpfn 10.4.0 does not import with the
scikit-learn of uv.lock), e.g. ~/venvs/rpfn-benchmarks/bin/python scripts/run_paper_a3_tabpfn.py --validation.
Only --rescore runs in the main environment (it needs no tabpfn).

Modes
  --validation  development run on the 135 validation triangles only (rule R2, asserted): F-A candidates
                {base, ay} x n_estimators {4, 8}; F-B candidates {full, diag} x {4, 8} by leave-one-company-out
                cross-validation; selects by mean validation CRPS of r_total and writes the tabpfn section of
                configs/paper_benchmarks.yaml. Output in runs/paper_a3_tabpfn_validation/.
  --official    all 885 triangles once with the selected candidates: F-A per triangle; F-B validation rows by
                leave-one-company-out, test rows with the 135 validation triangles as context. Saves the r_total draws
                and their SHA-256 (reports/paper_benchmarks/a3_tabpfn_predictions.npz/.json) before reading any test
                target, refuses to overwrite, then scores.
  --rescore     scores the committed prediction file again (checks its SHA-256).
  --smoke       three validation triangles, n_estimators 4, two F-B folds (R2); output in runs/paper_a3_tabpfn_smoke/.
Scoring writes reports/paper_benchmarks/a3_company_metrics.csv (tabpfn_fa, tabpfn_fa_comonotone, tabpfn_fb).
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
    KEY, OUT, load, load_checked, read_config, read_targets, save_once, score, select, sha256, write_config_section)
from src.baselines.tabpfn_reserving import (  # noqa: E402
    FA_SETS, FB_SETS, WEIGHTS_FILE, WEIGHTS_SHA256, fa_frames, fa_total, fb_categorical, fb_row, make_regressor,
    predict_quantiles)

SEED_TABPFN = 20261283
SEED_PERM = 20261284
K = 1000
N_EST = (4, 8)
PRED = OUT / "a3_tabpfn_predictions.npz"
METRICS = OUT / "a3_company_metrics.csv"


def _init() -> None:
    import torch
    torch.set_num_threads(1)


def _fa_task(args):
    gk, obs, fset, n_est = args
    t0 = time.perf_counter()
    try:
        x, y, xq, w = fa_frames(obs, fset)
        reg = make_regressor(n_est, SEED_TABPFN)
        reg.fit(x, y)
        q = predict_quantiles(reg, xq, K)
        ind = fa_total(q, w, np.random.default_rng([SEED_PERM, gk]))
        com = fa_total(q, w, None)
        return gk, ind, com, "ok", "", time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001  (failure rule of the plan: point mass at the paid CL reserve)
        return gk, np.full(K, np.nan), np.full(K, np.nan), "failed", f"{type(e).__name__}: {e}", time.perf_counter() - t0


def run_fa(obs: list, gidx: np.ndarray, fset: str, n_est: int, workers: int, progress: Path | None = None) -> dict:
    out = {"ind": np.full((len(obs), K), np.nan), "com": np.full((len(obs), K), np.nan),
           "status": [""] * len(obs), "note": [""] * len(obs), "seconds": np.zeros(len(obs))}
    pos = {int(g): k for k, g in enumerate(gidx)}
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers, initializer=_init) as pool:
        tasks = [(int(g), o, fset, n_est) for g, o in zip(gidx, obs)]
        for n, (gk, ind, com, st, note, sec) in enumerate(pool.imap_unordered(_fa_task, tasks), start=1):
            k = pos[gk]
            out["ind"][k], out["com"][k], out["status"][k], out["note"][k], out["seconds"][k] = ind, com, st, note, sec
            if progress is not None:
                el = time.time() - t0
                progress.write_text(f"F-A {fset}/{n_est}: {n}/{len(obs)}; {el / 60:.1f} min; "
                                    f"ETA {(len(obs) - n) * el / n / 60:.1f} min\n", encoding="utf-8")
    return out


def fb_predict(ctx_obs: list, ctx_y: np.ndarray, q_obs: list, fset: str, n_est: int) -> np.ndarray:
    """(n_query, K) quantile draws of r_total; context = ctx_obs with targets ctx_y."""
    _init()
    x = np.stack([fb_row(o, fset) for o in ctx_obs])
    xq = np.stack([fb_row(o, fset) for o in q_obs])
    reg = make_regressor(n_est, SEED_TABPFN, fb_categorical(fset))
    reg.fit(x, ctx_y)
    return predict_quantiles(reg, xq, K).T


def fb_loco(obs: list, meta: pd.DataFrame, y: np.ndarray, fset: str, n_est: int, max_folds: int | None = None) -> np.ndarray:
    """Leave-one-company-out predictions for the validation triangles in obs/meta (all validation)."""
    out = np.full((len(obs), K), np.nan)
    comps = sorted(meta.grcode.unique())[:max_folds]
    for g in comps:
        te = (meta.grcode == g).to_numpy()
        out[te] = fb_predict([o for o, t in zip(obs, te) if not t], y[~te], [o for o, t in zip(obs, te) if t], fset, n_est)
    return out


def crps_mean(draws: np.ndarray, y: np.ndarray, meta: pd.DataFrame) -> float:
    ok = np.isfinite(draws).all(axis=1)
    df = score(meta[ok], [d.astype(np.float32).astype(np.float64) for d in draws[ok]],
               np.median(draws[ok].astype(np.float32).astype(np.float64), axis=1), y[ok], "x")
    return float(df.crps.mean())


def tabpfn_info() -> dict:
    import sklearn
    import tabpfn
    import torch
    import tabpfn.model_loading as ml
    p = Path(ml.prepend_cache_path(WEIGHTS_FILE))
    sha = sha256(p)
    assert sha == WEIGHTS_SHA256, f"TabPFN weights {p} have SHA-256 {sha}, expected {WEIGHTS_SHA256}"
    return {"tabpfn": str(tabpfn.__version__), "scikit_learn": str(sklearn.__version__), "torch": str(torch.__version__),
            "numpy": str(np.__version__), "weights": WEIGHTS_FILE, "weights_sha256": sha,
            "weights_licence": "Prior Labs License 1.1 (Apache 2.0 with attribution: Built with PriorLabs-TabPFN)",
            "machine": platform.platform(), "device": "cpu"}


def write_selection(sel: pd.DataFrame) -> None:
    """Plan §5: lower mean validation CRPS; ties to the smaller feature set, then fewer estimators."""
    chosen = {}
    for fw, fsets in (("F-A", FA_SETS), ("F-B", FB_SETS)):
        s = sel[sel.framework == fw].copy()
        s["order"] = s.features.map({f: i for i, f in enumerate(fsets)}) * 10 + s.n_estimators
        best = s.sort_values(["crps_mean", "order"]).iloc[0]
        chosen[fw] = {"features": str(best.features), "n_estimators": int(best.n_estimators),
                      "validation_crps_mean": float(best.crps_mean)}
    records = json.loads(sel.to_json(orient="records"))
    write_config_section("tabpfn", {"fa": chosen["F-A"], "fb": chosen["F-B"], "K": K, "seed": SEED_TABPFN,
                                    "seed_permutation": SEED_PERM, "selection": records, **tabpfn_info()})
    print("selected:", chosen)


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--validation", action="store_true")
    g.add_argument("--select", action="store_true")
    g.add_argument("--official", action="store_true")
    g.add_argument("--rescore", action="store_true")
    g.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    obs, meta = load()
    gall = np.arange(len(meta))

    if args.smoke or args.validation:
        keep = (meta.split == "validation").to_numpy()
        gidx = gall[keep]
        o, m = select(obs, meta, validation_only=True)
        if args.smoke:
            o, m, gidx = o[:3], m.iloc[:3].reset_index(drop=True), gidx[:3]
        run = ROOT / ("runs/paper_a3_tabpfn_smoke" if args.smoke else "runs/paper_a3_tabpfn_validation")
        run.mkdir(parents=True, exist_ok=True)
        y = read_targets(m)  # validation targets only (R2 asserted in select)
        rows = []
        for fset in FA_SETS:
            for n_est in ((4,) if args.smoke else N_EST):
                t0 = time.time()
                r = run_fa(o, gidx, fset, n_est, args.workers, run / "progress.txt")
                rows.append({"framework": "F-A", "features": fset, "n_estimators": n_est,
                             "crps_mean": crps_mean(r["ind"], y, m),
                             "crps_mean_comonotone": crps_mean(r["com"], y, m),
                             "failed": sum(s != "ok" for s in r["status"]), "minutes": (time.time() - t0) / 60})
                print(rows[-1], flush=True)
        for fset in FB_SETS:
            for n_est in ((4,) if args.smoke else N_EST):
                t0 = time.time()
                d = fb_loco(o, m, y, fset, n_est, max_folds=2 if args.smoke else None)
                ok = np.isfinite(d).all(axis=1)
                rows.append({"framework": "F-B", "features": fset, "n_estimators": n_est,
                             "crps_mean": crps_mean(d[ok], y[ok], m[ok]), "crps_mean_comonotone": np.nan,
                             "failed": int((~ok).sum()) if not args.smoke else 0, "minutes": (time.time() - t0) / 60})
                print(rows[-1], flush=True)
        sel = pd.DataFrame(rows)
        sel.to_csv(run / "selection.csv", index=False)
        if args.smoke:
            return
        write_selection(sel)
        return

    if args.select:  # selection from the saved validation run (same rule)
        write_selection(pd.read_csv(ROOT / "runs/paper_a3_tabpfn_validation/selection.csv"))
        return

    cfg = read_config()["tabpfn"]
    if args.official:
        info0 = tabpfn_info()
        t0 = time.time()
        fa = run_fa(obs, gall, cfg["fa"]["features"], cfg["fa"]["n_estimators"], args.workers,
                    ROOT / "runs/paper_a3_tabpfn_official_progress.txt")
        t_fa = time.time() - t0
        val = (meta.split == "validation").to_numpy()
        vo, vm = [o for o, k in zip(obs, val) if k], meta[val].reset_index(drop=True)
        y_val = read_targets(vm)  # the F-B context: validation targets only
        fb = np.full((len(meta), K), np.nan)
        fb_status = np.array(["ok"] * len(meta), dtype=object)
        fb_note = np.array([""] * len(meta), dtype=object)
        t1 = time.time()
        fb[val] = fb_loco(vo, vm, y_val, cfg["fb"]["features"], cfg["fb"]["n_estimators"])
        try:
            fb[~val] = fb_predict(vo, y_val, [o for o, k in zip(obs, val) if not k], cfg["fb"]["features"],
                                  cfg["fb"]["n_estimators"])
        except Exception as e:  # noqa: BLE001
            fb_status[~val], fb_note[~val] = "failed", f"{type(e).__name__}: {e}"
        t_fb = time.time() - t1
        info = save_once(PRED, {"method": "TabPFN v2 regressor, zero-shot, post hoc A3", "fa": cfg["fa"],
                                "fb": cfg["fb"], "K": K, "n": len(meta), "minutes_fa": t_fa / 60,
                                "minutes_fb": t_fb / 60, "workers": args.workers, **info0},
                         fa_ind=fa["ind"].astype(np.float32), fa_com=fa["com"].astype(np.float32),
                         fb=fb.astype(np.float32), fa_status=np.array(fa["status"]).astype(str),
                         fa_note=np.array(fa["note"]).astype(str), fa_seconds=fa["seconds"],
                         fb_status=fb_status.astype(str), fb_note=fb_note.astype(str),
                         grcode=meta.grcode.to_numpy(), line=meta.line.to_numpy().astype(str),
                         split=meta.split.to_numpy().astype(str))
        print("saved predictions before reading test targets:", info["predictions_sha256"],
              f"F-A {t_fa / 60:.1f} min, F-B {t_fb / 60:.1f} min")
    z, info = load_checked(PRED)
    assert (z["grcode"] == meta.grcode.to_numpy()).all() and (z["line"] == meta.line.to_numpy()).all()
    cm = pd.read_csv(ROOT / "reports/phase4/company_metrics.csv")
    cl = meta[KEY].merge(cm[cm.method == "mack"][KEY + ["point_lr"]], how="left").point_lr.to_numpy()
    y = read_targets(meta)
    out = []
    for name, arr, st, note in (("tabpfn_fa", "fa_ind", "fa_status", "fa_note"),
                                ("tabpfn_fa_comonotone", "fa_com", "fa_status", "fa_note"),
                                ("tabpfn_fb", "fb", "fb_status", "fb_note")):
        draws, point = [], np.empty(len(meta))
        for k in range(len(meta)):
            x = np.array([cl[k]]) if z[st][k] != "ok" else z[arr][k].astype(np.float64)
            draws.append(x)
            point[k] = np.median(x)
        df = score(meta, draws, point, y, name, status=list(z[st]), note=list(z[note]))
        if name.startswith("tabpfn_fa"):
            df["seconds"] = z["fa_seconds"]
        out.append(df)
    met = pd.concat(out, ignore_index=True)
    met.to_csv(METRICS, index=False)
    print(met.groupby(["method", "split"]).agg(n=("crps", "size"), crps=("crps", "mean"), rre=("rre", "mean"),
                                               cover95=("cover_95", "mean")))


if __name__ == "__main__":
    main()
