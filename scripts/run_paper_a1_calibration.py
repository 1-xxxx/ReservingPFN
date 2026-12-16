"""Post hoc benchmark A1: the R8 widening procedure applied to every benchmark (docs/paper_benchmarks_plan.md §3).

For each benchmark b, its predictive draws of r_total are widened about their median, x_s = m + s (x - m), and s_b is
the value on the grid 0.50, 0.51, ..., 5.00 that minimises the mean CRPS over the 135 validation triangles (ties to
the smallest s), exactly the procedure of scripts/fit_r8.py. s_b is then applied unchanged to the test triangles.

Inputs (not in the repository, as for the Phase 1 tables): the saved Phase 1 draws in
runs/phase1_20261215T031556Z/predictions (SHA-256 checked against its outputs_sha256.json). PIC draws were not saved by
scripts/run_phase4_pic.py; they are regenerated with the same code, seed and triangle order, and PIC enters A1 only if
the regenerated draws reproduce every per-triangle metric of reports/phase4/pic_company_metrics.csv.

Outputs (reports/paper_benchmarks/): a1_objective.csv (validation objective on the grid), a1_scales.csv (s_b),
a1_company_metrics.csv (calibrated per-triangle metrics, both folds, methods <b>_cal), a1_checks.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.paper_benchmarks_common import KEY, OUT, load, read_targets, score, sha256  # noqa: E402
from scripts.run_phase4_test import R4_MIN_CELLS  # noqa: E402
from src.baselines.pic import PICFailure, fit_predict  # noqa: E402
from src.eval.calibration import S_GRID  # noqa: E402
from src.eval.metrics import company_metrics  # noqa: E402

P1_RUN = ROOT / "runs/phase1_20261215T031556Z"
P1_METHODS = ("mack", "odp_bootstrap", "bf", "bayes_csr", "deep_triangle")
METHODS = ("mack", "odp_bootstrap", "bf", "bayes_csr", "bayes_csr_r4", "deep_triangle", "pic")
PIC_SEED = 20261264  # scripts/run_phase4_pic.py
CHECK_COLS = ["point_lr", "crps", "pit", "cover_75", "width_75", "cover_90", "width_90", "cover_95", "width_95",
              "cover_99_5", "width_99_5"]


def crps_curve(x: np.ndarray, y: float, grid: np.ndarray) -> np.ndarray:
    """CRPS of the widened draws m + s (x - m) for every s in grid (main-table sample estimator, which scales by s)."""
    x = np.sort(x)
    n = x.size
    m = np.median(x)
    if n == 1:
        return np.abs(x[0] - y) * np.ones(len(grid))
    i = np.arange(1, n + 1)
    e_xx = 2.0 / (n * (n - 1)) * np.sum((2 * i - n - 1) * x)
    t1 = np.abs(m + grid[:, None] * (x[None, :] - m) - y).mean(axis=1)
    return t1 - 0.5 * grid * e_xx


def widen(x: np.ndarray, s: float) -> np.ndarray:
    if s == 1.0:
        return x
    m = np.median(x)
    return m + s * (x - m)


def phase1_draws(meta: pd.DataFrame) -> tuple[dict, dict]:
    """{method: [draws in amounts]} in meta order, and {method: [point in amounts]}; SHA-256 of every file checked."""
    sums = json.loads((P1_RUN / "outputs_sha256.json").read_text(encoding="utf-8"))
    draws: dict = {m: [None] * len(meta) for m in P1_METHODS}
    points: dict = {m: np.full(len(meta), np.nan) for m in P1_METHODS}
    pos = {(v, ln, int(g)): k for k, (v, ln, g) in enumerate(meta[KEY].itertuples(index=False))}
    for (v, ln), _ in meta.groupby(["vintage", "line"], sort=False):
        for m in P1_METHODS:
            f = P1_RUN / "predictions" / v / ln / f"{m}.npz"
            rel = f.relative_to(ROOT).as_posix()
            assert sha256(f) == sums[rel], f"{rel}: SHA-256 differs from outputs_sha256.json"
            z = np.load(f, allow_pickle=False)
            for k, g in enumerate(z["grcode"]):
                row = z["total_samples"][k]
                j = pos[(v, ln, int(g))]
                draws[m][j] = row[np.isfinite(row)]
                points[m][j] = float(z["point"][k])
    assert all(d is not None for m in P1_METHODS for d in draws[m])
    return draws, points


def pic_draws(obs: list, meta: pd.DataFrame, cl_lr: np.ndarray) -> tuple[list, np.ndarray, list]:
    """Regenerates the PIC run of scripts/run_phase4_pic.py: same seed, one generator through the triangles in order."""
    rng = np.random.default_rng(PIC_SEED)
    draws, points, status = [], np.empty(len(obs)), []
    for k, o in enumerate(obs):
        try:
            r = fit_predict(o, rng=rng)
            draws.append(r["samples"])
            points[k] = r["point"]
            status.append("ok")
        except PICFailure:
            p = float(cl_lr[k]) * float(np.sum(o.ep_net))
            draws.append(np.array([p]))
            points[k] = p
            status.append("failed_pic")
    return draws, points, status


def main() -> None:
    obs, meta = load()
    ep = meta.ep_total.to_numpy()
    p1 = pd.read_csv(ROOT / "reports/phase1_company_metrics.csv")
    p1["grcode"] = p1.grcode.astype(int)
    cl_lr = meta[KEY].merge(p1[p1.method == "mack"][KEY + ["point_lr"]], how="left").point_lr.to_numpy()
    assert np.isfinite(cl_lr).all()
    draws_amt, points_amt = phase1_draws(meta)
    pic_d, pic_p, pic_status = pic_draws(obs, meta, cl_lr)
    draws_amt["pic"], points_amt["pic"] = pic_d, pic_p

    # LR-scale draws (the division of company_metrics) and points; R4 rows of Bayes CSR become point masses
    lr = {m: [np.asarray(d, float) / e for d, e in zip(draws_amt[m], ep)] for m in draws_amt}
    pt = {m: points_amt[m] / ep for m in points_amt}
    r4 = (meta.n_pos_paid < R4_MIN_CELLS).to_numpy()
    lr["bayes_csr_r4"] = [np.array([c]) if h else x for x, c, h in zip(lr["bayes_csr"], cl_lr, r4)]
    pt["bayes_csr_r4"] = np.where(r4, cl_lr, pt["bayes_csr"])

    val = (meta.split == "validation").to_numpy()
    iv = np.where(val)[0]

    # s_b from the validation fold only (validation targets only), written before any test target is read
    y_val = read_targets(meta.iloc[iv])
    obj, scales = [], []
    for m in METHODS:
        curve = np.mean([crps_curve(lr[m][k], yk, S_GRID) for k, yk in zip(iv, y_val)], axis=0)
        s_b = float(S_GRID[int(np.argmin(curve))])
        obj.append(pd.DataFrame({"method": m, "s": S_GRID, "val_crps_mean": curve}))
        scales.append({"method": m, "s_b": s_b, "val_crps_raw": float(curve[np.where(S_GRID == 1.0)[0][0]]),
                       "val_crps_cal": float(curve.min()),
                       "fitted_on_training_companies": m in ("bf", "deep_triangle")})
    obj, scales = pd.concat(obj, ignore_index=True), pd.DataFrame(scales)
    OUT.mkdir(parents=True, exist_ok=True)
    obj.to_csv(OUT / "a1_objective.csv", index=False)
    scales.to_csv(OUT / "a1_scales.csv", index=False)

    y = read_targets(meta)
    assert np.array_equal(y[iv], y_val)

    # checks at s = 1: the stored per-triangle metrics are reproduced
    checks = {}
    ref = pd.concat([p1.assign(method=p1.method), pd.read_csv(ROOT / "reports/phase4/pic_company_metrics.csv")],
                    ignore_index=True)
    ref["grcode"] = ref.grcode.astype(int)
    for m in ("mack", "odp_bootstrap", "bf", "bayes_csr", "deep_triangle", "pic"):
        r = meta[KEY].merge(ref[ref.method == m][KEY + CHECK_COLS + (["status"] if m == "pic" else [])], how="left")
        worst = 0.0
        for k in range(len(meta)):
            got = company_metrics(points_amt[m][k], draws_amt[m][k], float(y[k] * ep[k]), float(ep[k]))
            worst = max(worst, max(abs(got[c] - r.at[k, c]) for c in CHECK_COLS))
        if m == "pic":
            worst = worst if list(r.status) == pic_status else float("inf")
        checks[m] = {"max_abs_diff_vs_committed_metrics": worst, "ok": bool(worst <= 1e-12)}
    use = [m for m in METHODS if checks[m if m != "bayes_csr_r4" else "bayes_csr"]["ok"]]
    left_out = [m for m in METHODS if m not in use]
    scales = scales[scales.method.isin(use)].reset_index(drop=True)

    # apply s_b to every triangle (both folds); validation rows are in-sample
    met = []
    for _, row in scales.iterrows():
        m, s = row.method, float(row.s_b)
        d = [widen(x, s) for x in lr[m]]
        df = score(meta, d, pt[m], y, f"{m}_cal")
        df["s_b"] = s
        met.append(df)
    met = pd.concat(met, ignore_index=True)
    met.to_csv(OUT / "a1_company_metrics.csv", index=False)
    cov = met[met.split == "validation"].groupby("method").cover_95.mean()
    raw = pd.concat([score(meta.iloc[np.where(val)[0]], [lr[m][k] for k in np.where(val)[0]], pt[m][val], y[val], m)
                     for m in use], ignore_index=True).groupby("method").cover_95.mean()
    scales["val_cover95_raw"] = scales.method.map(raw)
    scales["val_cover95_cal"] = scales.method.map(lambda m: cov[f"{m}_cal"])
    scales.to_csv(OUT / "a1_scales.csv", index=False)
    (OUT / "a1_checks.json").write_text(json.dumps({"checks_at_s_1": checks, "left_out": left_out,
                                                    "pic_failed": int(sum(s != "ok" for s in pic_status))},
                                                   indent=2), encoding="utf-8")
    print(scales.to_string(index=False))
    print(json.dumps(checks, indent=1), "left out:", left_out)


if __name__ == "__main__":
    main()
