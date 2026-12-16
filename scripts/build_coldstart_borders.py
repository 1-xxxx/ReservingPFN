"""Bucket borders for the cold-start extension (docs/phase4_plan.md, boundary 1).

AY queries keep the main borders. The total query covers only the retained latest k accident years
(k uniform on the configured range), so its borders are rebuilt from frozen-prior draws truncated the same way.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_pfn import cold_start_mask  # noqa: E402
from src.model.bar_distribution import edges_from_samples, tail_scales  # noqa: E402
from src.prior_engine.generator import PriorConfig, generate  # noqa: E402


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs/phase3_pfn.yaml").read_text(encoding="utf-8"))
    bc, cb = cfg["borders"], cfg["coldstart_borders"]
    k_min, k_max = cfg["ablations"]["coldstart_5m"]["cold_start"]
    prior_path = ROOT / cfg["prior_config"]
    prior = PriorConfig.from_dict(yaml.safe_load(prior_path.read_text(encoding="utf-8"))["prior"])
    gen = torch.Generator().manual_seed(int(cb["seed"]))
    kgen = torch.Generator().manual_seed(int(cb["k_seed"]))
    ys, done, n = [], 0, int(cb["n_samples"])
    while done < n:
        b = generate(prior, min(int(cb["batch_size"]), n - done), gen)
        m = cold_start_mask(len(b), k_min, k_max, kgen)
        tot = (b.target_r * b.ep * m).sum(1) / (b.ep * m).sum(1)
        ys.append(tot.numpy().astype(np.float64))
        done += len(b)
    y = np.concatenate(ys)
    main_b = np.load(ROOT / bc["out"])
    e = edges_from_samples(y, int(bc["n_buckets"]) - 1, zero_halfwidth=float(bc["zero_halfwidth"]),
                           min_neg_buckets=int(bc["min_neg_buckets"]), n_tail=int(bc["n_tail"]), tail_min=float(bc["tail_min"]))
    sl, sr = tail_scales(y, e)
    edges = main_b["edges"].copy()
    scales = main_b["tail_scale"].copy()
    edges[-1], scales[-1] = e, (sl, sr)
    out = ROOT / cfg["ablations"]["coldstart_5m"]["borders_out"]
    np.savez(out, edges=edges.astype(np.float32), tail_scale=scales.astype(np.float32), query_names=main_b["query_names"],
             prior_sha256=hashlib.sha256(prior_path.read_bytes()).hexdigest(), seed=int(cb["seed"]), n_samples=n,
             k_range=np.array([k_min, k_max]))
    print(f"wrote {out}: total edges {e[0]:.4f} .. {e[-1]:.4f}, negative buckets {int(np.sum(e <= -bc['zero_halfwidth'])) - 1}, "
          f"tail scales {sl:.3f} / {sr:.3f}, share negative {np.mean(y < 0):.4f}, mass outside {np.mean((y < e[0]) | (y > e[-1])):.5f}")


if __name__ == "__main__":
    main()
