"""One-command reproduction of the Phase 4 tables on a CPU.

Needs data/processed (python scripts/download_schedule_p.py; python scripts/run_phase0.py) and the committed files
listed in PRECOMPUTED below.

What is recomputed here:
1. Inference. ReservingPFN (models/reservingpfn_3b.pt) on all 885 triangles, and the cold-start extension model
   (models/reservingpfn_coldstart.pt) at every k = 1..10, all on CPU. The logits are compared
   with the committed prediction files; a deviation above LOGIT_TOL makes the run fail (exit code 1).
2. Tables. Every Phase 4 analysis script is rerun. They score the COMMITTED prediction files (the ones the tables
   were computed from; step 1 checks that fresh inference reproduces them), rebuild the boundary, cold-start,
   ablation summary (table_ablations.csv, from the committed per-triangle ablation metrics), ablation-test,
   cluster-bootstrap and post hoc tables (including the Monte Carlo precision of the cold-start intervals, the
   500,000-resample recomputation of the third-round review's check and the count of distinct post hoc comparisons),
   and the paper figures and LaTeX tables. The post hoc benchmark comparisons A1-A3 (docs/paper_benchmarks_plan.md):
   CCL and TabPFN rescored from their committed draws, every A1 widening factor re-derived from the committed
   validation objective, and all their summaries, paired tests and LaTeX tables; the CCL check against Meyers (2015)
   and the scoring of its diagnostic refit (reports/paper_benchmarks/ccl_check.md), from their committed draws.
   The analyses added in the paper revision (reports/paper_revision/, docs/paper_revision_plan.md section 9).
3. Comparison. Every table this run rewrote is compared with git HEAD and classed as
   - bitwise identical: the same bytes (line endings ignored);
   - numerically equivalent: same rows, columns and text, every number within ATOL + RTOL * max(|a|, |b|);
   - failed: anything else. Any failed table makes the run fail (exit code 1).

What is NOT recomputed (precomputed results committed to git, see PRECOMPUTED): model training (all models need the
Mac Studio GPU, scripts/train_pfn.py), the Phase 1 baselines, the inflation-injection reruns of the baselines,
the PIC test run, the per-triangle evaluation of the ablation, MLP, seed (500k, 2M and 5M) and capacity models
(their checkpoints are not in the repository; the summary table and the paired tests built from that evaluation are
recomputed), the conjugate analytic-posterior check, and for A1-A3 the calibrated per-triangle metrics of A1 (from
the Phase 1 draws, which are not in the repository, and the PIC regeneration), the CCL fits (including the diagnostic
refit with the monograph prior) and the TabPFN inference.
"""
from __future__ import annotations

import io
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_pfn_validation import inputs  # noqa: E402
from scripts.run_phase4_coldstart import KS, load_coldstart_model, predict_k  # noqa: E402
from scripts.run_phase4_coldstart_curve import KS_79, KS_NEW  # noqa: E402
from scripts.run_phase4_test import CKPT, PRED, load_all  # noqa: E402
from src.data.pipeline import Phase0Config  # noqa: E402
from src.data.schedule_p import extract_features  # noqa: E402
from src.model.reserving_pfn import PFNConfig, ReservingPFN  # noqa: E402

P4 = ROOT / "reports/phase4"
COLD_CKPT = ROOT / "models/reservingpfn_coldstart.pt"
# float32 inference differs slightly between CPU architectures (x86 laptop, Apple silicon): the same machine
# reproduces bit for bit, across machines logits differ by up to a few 1e-5 and extreme-quantile widths by up to a
# few 1e-4 relative.
LOGIT_TOL = 1e-4
ATOL, RTOL = 1e-6, 1e-3
PRECOMPUTED = [
    ("reports/phase4/pfn_predictions.npz", "main-model test predictions (checked against fresh inference)"),
    ("reports/phase4/coldstart_predictions.npz", "cold-start k = 4, 5 predictions (checked against fresh inference)"),
    ("reports/phase4/coldstart_curve_predictions.npz", "cold-start curve predictions (checked against fresh inference)"),
    ("reports/phase4/coldstart_curve_k79_predictions.npz", "cold-start k = 7, 9 predictions (checked against fresh inference)"),
    ("reports/phase1_company_metrics.csv, reports/phase4/baseline_quantiles.csv", "Phase 1 baseline predictions"),
    ("reports/phase4/table_boundary_b2b_inflation.csv and per-company files", "inflation-injection baseline reruns"),
    ("reports/phase4/ablations_company_metrics.csv, ablations_models.csv",
     "ablation, MLP, seed (500k, 2M, 5M) and capacity model evaluations (checkpoints not in the repository)"),
    ("reports/phase4/pic_company_metrics.csv", "PIC test run"),
    ("reports/phase4/conjugate_check.csv", "conjugate analytic-posterior check"),
    ("models/*.pt", "trained checkpoints (training is not rerun)"),
    ("reports/paper_benchmarks/a1_company_metrics.csv, a1_scales.csv, a1_objective.csv",
     "A1 calibrated benchmark metrics (scripts/run_paper_a1_calibration.py on the Phase 1 draws and regenerated PIC draws)"),
    ("reports/paper_benchmarks/a2_ccl_predictions.npz", "A2 CCL fits (scripts/run_paper_a2_ccl.py --official, rescored here)"),
    ("reports/paper_benchmarks/a2_ccl_validation_monograph.npz, a2_ccl_diag_meyers200.npz, a2_ccl_diag_353.npz",
     "CCL fits with the monograph prior (validation selection run; diagnostic refit, scripts/run_paper_a2_ccl_diagnostic.py "
     "--fit and --sampler), scored here"),
    ("reports/paper_benchmarks/a3_tabpfn_predictions.npz",
     "A3 TabPFN inference (scripts/run_paper_a3_tabpfn.py --official in requirements/benchmarks.txt, rescored here)"),
]


def run(*args: str) -> None:
    print("$ python", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-W", "ignore", *args], cwd=ROOT, check=True)


def committed(path: str) -> bytes | None:
    r = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=ROOT, capture_output=True)
    return r.stdout if r.returncode == 0 else None


def compare(ref: bytes, path: Path) -> tuple[str, float, float]:
    """('bitwise' | 'equivalent' | 'failed', max absolute difference, max relative difference)."""
    new = path.read_bytes()
    if ref.replace(b"\r\n", b"\n") == new.replace(b"\r\n", b"\n"):
        return "bitwise", 0.0, 0.0
    if path.suffix != ".csv":
        return "failed", float("inf"), float("inf")
    x, y = pd.read_csv(io.BytesIO(ref), low_memory=False), pd.read_csv(path, low_memory=False)
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        return "failed", float("inf"), float("inf")
    worst_abs, worst_rel, ok_all = 0.0, 0.0, True
    for c in x.columns:
        if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c]):
            u, v = x[c].to_numpy(float), y[c].to_numpy(float)
            if not np.array_equal(np.isnan(u), np.isnan(v)):
                return "failed", float("inf"), float("inf")
            m = ~np.isnan(u)
            diff, scale = np.abs(u[m] - v[m]), np.maximum(np.abs(u[m]), np.abs(v[m]))
            if diff.size:
                worst_abs = max(worst_abs, float(diff.max()))
                worst_rel = max(worst_rel, float((diff / np.maximum(scale, 1e-300)).max()))
                ok_all &= bool(np.all(diff <= ATOL + RTOL * scale))
        elif not (x[c].fillna("").astype(str) == y[c].fillna("").astype(str)).all():
            return "failed", float("inf"), float("inf")
    return ("equivalent" if ok_all else "failed"), worst_abs, worst_rel


def check_logits(name: str, fresh: np.ndarray, path: Path, grcode: np.ndarray, k: np.ndarray | None = None) -> float:
    z = np.load(path, allow_pickle=True)
    assert (z["grcode"] == grcode).all(), f"{name}: triangle order differs from {path.name}"
    if k is not None:
        assert (z["k"] == k).all(), f"{name}: k order differs from {path.name}"
    dev = float(np.max(np.abs(fresh - z["logits"])))
    print(f"   {name}: max |logit - committed| = {dev:.2e} ({'OK' if dev <= LOGIT_TOL else 'ABOVE TOLERANCE'})")
    return dev


def main() -> int:
    t0 = time.time()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    obs, meta = load_all(p0.processed_dir)
    grc = meta.grcode.to_numpy()
    print("1. inference on CPU (fresh) against the committed prediction files")
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = ReservingPFN(PFNConfig.from_dict(ck["model_cfg"]))
    model.load_state_dict(ck["model"])
    model.eval()
    tok, rel = inputs(obs)
    t1 = time.time()
    with torch.no_grad():
        logits = torch.cat([model(tok[k:k + 256], rel[k:k + 256]) for k in range(0, len(tok), 256)]).numpy()
    print(f"   main model: {len(meta)} triangles in {time.time() - t1:.1f} s")
    devs = {"main model": check_logits("main model", logits, PRED, grc)}
    cold, _ = load_coldstart_model(COLD_CKPT)
    tok_full = torch.as_tensor(np.stack([extract_features(o) for o in obs]), dtype=torch.float32)
    ep = torch.as_tensor(np.stack([o.ep_net for o in obs]), dtype=torch.float32)
    for name, ks, path in (("cold start k = 4, 5", KS, P4 / "coldstart_predictions.npz"),
                           ("cold-start curve", KS_NEW, P4 / "coldstart_curve_predictions.npz"),
                           ("cold-start k = 7, 9", KS_79, P4 / "coldstart_curve_k79_predictions.npz")):
        fresh = torch.cat([predict_k(cold, tok_full, ep, k) for k in ks]).numpy()
        devs[name] = check_logits(name, fresh, path, np.concatenate([grc] * len(ks)), np.repeat(ks, len(grc)))
    infer_ok = all(v <= LOGIT_TOL for v in devs.values())

    print("2. rebuilding the tables from the committed prediction files")
    run("scripts/run_phase4_test.py", "--rescore")
    run("scripts/run_phase4_boundaries.py")
    run("scripts/run_phase4_coldstart.py", "--run", "models/reservingpfn_coldstart.pt", "--rescore")
    run("scripts/run_phase4_coldstart_curve.py", "--rescore")
    run("scripts/run_phase4_ablations_eval.py", "--retable")  # summary of the committed ablation/seed metrics
    for script in ("run_phase4_coldstart_tests.py", "run_phase4_coldstart_outlier.py", "run_phase4_coldstart_bf_sensitivity.py",
                   "run_phase4_coldstart_bootstrap_mc.py",  # reads the per-triangle CRPS written by the line before
                   "run_phase4_ablation_tests.py", "run_phase4_pic_sensitivity.py",
                   "run_phase4_cluster_bootstrap.py", "run_phase4_review_extras.py", "run_phase4_sparse_diagnostic.py",
                   "run_phase4_review_check.py"):  # 500,000-resample recomputation of the third-round review's check
        run(f"scripts/{script}")
    run("scripts/make_paper_outputs.py")
    run("scripts/run_paper_a2_ccl.py", "--rescore")  # post hoc benchmarks A1-A3 (docs/paper_benchmarks_plan.md)
    run("scripts/run_paper_a3_tabpfn.py", "--rescore")
    run("scripts/run_paper_benchmarks_stats.py")
    run("scripts/run_paper_a2_ccl_check.py")  # descriptive CCL diagnostics, not comparisons (ccl_check.md)
    run("scripts/run_paper_a2_ccl_diagnostic.py", "--score")
    run("scripts/run_paper_revision_analyses.py")  # paper revision (docs/paper_revision_plan.md, section 9)
    run("scripts/run_phase4_comparison_count.py")  # last: counts the rows of the tables written above, A1-A3 included

    print("3. comparing every table this run rewrote with git HEAD")
    classes = {"bitwise": [], "equivalent": [], "failed": []}
    for p in sorted([*P4.glob("*.csv"), *(ROOT / "reports/paper_benchmarks").glob("*.csv"),
                     *(ROOT / "reports/paper_revision").glob("*.csv"),
                     *(ROOT / "reports/paper_tables").glob("*.tex")]):
        rel_p = p.relative_to(ROOT).as_posix()
        ref = committed(rel_p)
        if ref is None or p.stat().st_mtime < t0:  # only the tables this run rewrote
            continue
        cls, da, dr = compare(ref, p)
        classes[cls].append(rel_p if cls == "bitwise" else f"{rel_p} (max abs {da:.1e}, max rel {dr:.1e})")
    n = sum(len(v) for v in classes.values())
    print(f"   {n} tables: bitwise identical {len(classes['bitwise'])}; numerically equivalent "
          f"{len(classes['equivalent'])} (|a - b| <= {ATOL:g} + {RTOL:g} * max(|a|, |b|)); failed {len(classes['failed'])}")
    for c in ("equivalent", "failed"):
        for f in classes[c]:
            print(f"   {c}: {f}")
    print("   relying on precomputed results (not recomputed):")
    for f, what in PRECOMPUTED:
        print(f"   - {f}: {what}")
    ok = infer_ok and not classes["failed"]
    print(f"total {time.time() - t0:.0f} s; inference {'within' if infer_ok else 'OUTSIDE'} tolerance {LOGIT_TOL:g}; "
          f"{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
