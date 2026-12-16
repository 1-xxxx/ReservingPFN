"""Bucket borders for the conjugate analytic-posterior check (Phase 4 reviewer item P1), same procedure as
scripts/build_borders.py but from draws of the conjugate prior in configs/phase3_pfn.yaml (conjugate_prior)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_pfn import conjugate_sha  # noqa: E402
from src.model.bar_distribution import edges_from_samples, tail_scales  # noqa: E402
from src.model.reserving_pfn import QUERY_NAMES, targets  # noqa: E402
from src.prior_engine.conjugate import ConjugateConfig, generate_conjugate  # noqa: E402


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs/phase3_pfn.yaml").read_text(encoding="utf-8"))
    bc, cc = cfg["borders"], cfg["conjugate_check"]
    prior = ConjugateConfig.from_dict(cfg["conjugate_prior"])
    gen = torch.Generator().manual_seed(int(cc["borders_seed"]))
    n, ys = int(cc["borders_n"]), []
    for k in range(0, n, 20_000):
        b = generate_conjugate(prior, min(20_000, n - k), gen)
        ys.append(targets(b.target_r, b.target_r_total).numpy().astype(np.float64))
    y = np.concatenate(ys)
    edges, scales = [], []
    for q in range(y.shape[1]):
        e = edges_from_samples(y[:, q], int(bc["n_buckets"]) - 1, zero_halfwidth=float(bc["zero_halfwidth"]),
                               min_neg_buckets=int(bc["min_neg_buckets"]), n_tail=int(bc["n_tail"]), tail_min=float(bc["tail_min"]))
        edges.append(e)
        scales.append(tail_scales(y[:, q], e))
    out = ROOT / cfg["ablations"]["conjugate_1m"]["borders_out"]
    np.savez(out, edges=np.array(edges, dtype=np.float32), tail_scale=np.array(scales, dtype=np.float32),
             query_names=np.array(QUERY_NAMES), prior_sha256=conjugate_sha(cfg), seed=int(cc["borders_seed"]), n_samples=n)
    print(f"wrote {out}; total query edges {edges[-1][0]:.4f} .. {edges[-1][-1]:.4f}")


if __name__ == "__main__":
    main()
