"""Build the per-query bucket edges and tail scales of the bar distribution from the frozen
Phase 2 prior (synthetic data only; no company data is read).

    uv run python scripts/build_borders.py          # writes configs/phase3_borders.npz
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model.bar_distribution import edges_from_samples, tail_scales  # noqa: E402
from src.model.reserving_pfn import QUERY_NAMES, targets  # noqa: E402
from src.prior_engine.generator import PriorConfig, generate  # noqa: E402
from src.utils.run_record import start_run, write_manifest, write_progress  # noqa: E402


def main() -> None:
    cfg_all = yaml.safe_load((ROOT / "configs/phase3_pfn.yaml").read_text(encoding="utf-8"))
    bcfg = cfg_all["borders"]
    prior_path = ROOT / cfg_all["prior_config"]
    prior = PriorConfig.from_dict(yaml.safe_load(prior_path.read_text(encoding="utf-8"))["prior"])
    run_dir, log = start_run("phase3_borders", cfg_all)

    gen = torch.Generator().manual_seed(int(bcfg["seed"]))
    n, bs = int(bcfg["n_samples"]), int(bcfg["batch_size"])
    ys, done, t0 = [], 0, time.time()
    while done < n:
        b = generate(prior, min(bs, n - done), gen)
        ys.append(targets(b.target_r, b.target_r_total).numpy().astype(np.float64))
        done += len(b)
        write_progress(run_dir, done, n, t0, "sampling prior targets")
    y = np.concatenate(ys)
    log.info("prior targets: %s", y.shape)

    k = int(bcfg["n_buckets"])
    edges, scales, rows = [], [], []
    for q, name in enumerate(QUERY_NAMES):
        e = edges_from_samples(y[:, q], k - 1, zero_halfwidth=float(bcfg["zero_halfwidth"]),
                               min_neg_buckets=int(bcfg["min_neg_buckets"]), n_tail=int(bcfg["n_tail"]),
                               tail_min=float(bcfg["tail_min"]))
        sl, sr = tail_scales(y[:, q], e)
        edges.append(e)
        scales.append((sl, sr))
        rows.append({"query": name, "left_edge": e[0], "right_edge": e[-1], "neg_buckets": int(np.sum(e <= -bcfg["zero_halfwidth"])) - 1,
                     "tail_scale_left": sl, "tail_scale_right": sr, "share_negative": float(np.mean(y[:, q] < 0)),
                     "share_zero": float(np.mean(y[:, q] == 0)), "mass_left_tail": float(np.mean(y[:, q] < e[0])),
                     "mass_right_tail": float(np.mean(y[:, q] > e[-1]))})
        log.info("%s", rows[-1])

    out = ROOT / bcfg["out"]
    np.savez(out, edges=np.array(edges, dtype=np.float32), tail_scale=np.array(scales, dtype=np.float32),
             query_names=np.array(QUERY_NAMES), prior_sha256=hashlib.sha256(prior_path.read_bytes()).hexdigest(),
             seed=int(bcfg["seed"]), n_samples=n)
    (run_dir / "borders_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    write_manifest(run_dir, [out, run_dir / "borders_summary.json"])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
