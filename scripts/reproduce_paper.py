"""One-command reproduction of the Phase 4 main tables on a CPU laptop.

Needs data/processed (python scripts/download_schedule_p.py; python scripts/run_phase0.py) and the committed files
models/reservingpfn_3b.pt, reports/phase4/pfn_predictions.npz, reports/phase4/baseline_quantiles.csv,
reports/phase1_company_metrics.csv.

1. Re-runs ReservingPFN inference on CPU for all 885 triangles and compares the logits with the committed
   predictions (the committed file is what the tables were computed from).
2. Re-scores the committed predictions, rebuilds the boundary tables, re-runs the cold-start extension model
   (models/reservingpfn_coldstart.pt) on CPU, re-runs the post hoc analyses, and rebuilds the paper figures and tables.
3. Compares every regenerated CSV and LaTeX table with the committed version (git HEAD).
Ablation and inflation-injection tables are rebuilt from their committed per-company files; retraining the
ablation models needs the Mac Studio (scripts/train_pfn.py --ablation NAME).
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
from scripts.run_phase4_test import CKPT, PRED, load_all  # noqa: E402
from src.data.pipeline import Phase0Config  # noqa: E402
from src.model.reserving_pfn import PFNConfig, ReservingPFN  # noqa: E402


def run(*args: str) -> None:
    print("$ python", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-W", "ignore", *args], cwd=ROOT, check=True)


def committed(path: str) -> bytes | None:
    r = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=ROOT, capture_output=True)
    return r.stdout if r.returncode == 0 else None


# float32 inference and quantile arithmetic differ slightly between CPU architectures (x86 laptop, Apple silicon):
# the same machine reproduces bit for bit; across machines, extreme-quantile widths and pinball losses differ by up to
# a few 1e-4 relative. Each file is classed as identical (rel <= 1e-9), float32-level (rel <= 1e-3) or different.
EXACT, FLOAT32 = 1e-9, 1e-3


def csv_deviation(a: bytes, b: Path) -> float:
    """Largest relative deviation over numeric cells beyond 1e-6 absolute (inf if structure or text differs)."""
    x, y = pd.read_csv(io.BytesIO(a)), pd.read_csv(b)
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        return float("inf")
    worst = 0.0
    for c in x.columns:
        if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c]):
            u, v = x[c].to_numpy(float), y[c].to_numpy(float)
            if not np.array_equal(np.isnan(u), np.isnan(v)):
                return float("inf")
            ok = ~np.isnan(u)
            # relative deviation beyond an absolute floor of 1e-6 (cells near zero, e.g. tiny pinball losses)
            d = np.maximum(np.abs(u[ok] - v[ok]) - 1e-6, 0.0) / np.maximum(np.maximum(np.abs(u[ok]), np.abs(v[ok])), 1e-12)
            worst = max(worst, float(d.max()) if d.size else 0.0)
        elif not (x[c].fillna("").astype(str) == y[c].fillna("").astype(str)).all():
            return float("inf")
    return worst


def main() -> int:
    t0 = time.time()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    obs, meta = load_all(p0.processed_dir)
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = ReservingPFN(PFNConfig.from_dict(ck["model_cfg"]))
    model.load_state_dict(ck["model"])
    model.eval()
    tok, rel = inputs(obs)
    t1 = time.time()
    with torch.no_grad():
        logits = torch.cat([model(tok[k:k + 256], rel[k:k + 256]) for k in range(0, len(tok), 256)]).numpy()
    t_inf = time.time() - t1
    z = np.load(PRED, allow_pickle=True)
    assert (z["grcode"] == meta.grcode.to_numpy()).all()
    dev = float(np.max(np.abs(logits - z["logits"])))
    print(f"1. inference: {len(meta)} triangles in {t_inf:.1f} s on CPU; max |logit - committed| = {dev:.2e}")

    run("scripts/run_phase4_test.py", "--rescore")
    run("scripts/run_phase4_boundaries.py")
    run("scripts/run_phase4_coldstart.py", "--run", "models/reservingpfn_coldstart.pt", "--rescore")
    run("scripts/run_phase4_coldstart_curve.py", "--rescore")
    for script in ("run_phase4_coldstart_tests.py", "run_phase4_ablation_tests.py", "run_phase4_cluster_bootstrap.py",
                   "run_phase4_review_extras.py", "run_phase4_sparse_diagnostic.py"):
        run(f"scripts/{script}")
    run("scripts/make_paper_outputs.py")

    bad, near, n = [], [], 0
    for p in sorted([*(ROOT / "reports/phase4").glob("*.csv"), *(ROOT / "reports/paper_tables").glob("*.tex")]):
        rel_p = p.relative_to(ROOT).as_posix()
        ref = committed(rel_p)
        if ref is None or p.stat().st_mtime < t0:  # count only the tables this run rewrote
            continue
        n += 1
        if p.suffix == ".csv":
            dv = csv_deviation(ref, p)
        else:
            dv = 0.0 if ref.replace(b"\r\n", b"\n") == p.read_bytes().replace(b"\r\n", b"\n") else float("inf")
        if dv > FLOAT32:
            bad.append(rel_p)
        elif dv > EXACT:
            near.append(f"{rel_p} (max rel {dv:.1e})")
    print(f"2-3. regenerated {n} committed tables; identical: {n - len(bad) - len(near)}; "
          f"float32-level only: {near or 'none'}; different: {bad or 'none'}")
    print(f"total {time.time() - t0:.0f} s; logits deviation {'OK' if dev < 1e-4 else 'ABOVE 1e-4'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
