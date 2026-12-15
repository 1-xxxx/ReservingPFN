"""Export a trained ReservingPFN to ONNX and check CPU inference (spec section 3, Phase 3).

Checks:
  * maximum absolute deviation of the ONNX Runtime CPU logits from PyTorch CPU logits (< 1e-4),
    on 2,000 synthetic triangles from the fixed synthetic validation seed;
  * the same on the 135 validation-fold triangles (inputs only; targets are not read);
  * per-triangle latency on CPU for batch 1 and batch 256, PyTorch and ONNX Runtime.

Usage: python scripts/export_onnx.py --run runs/phase3_3b_... [--report]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_pfn_validation import inputs, load_validation  # noqa: E402
from scripts.train_pfn import load_bar, synthetic_set  # noqa: E402
from src.model.reserving_pfn import PFNConfig, ReservingPFN  # noqa: E402
from src.prior_engine.generator import PriorConfig  # noqa: E402

TOL = 1e-4


def timed(fn, reps: int) -> float:
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


def main() -> None:
    import onnxruntime as ort

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    run = Path(args.run)
    cfg = yaml.safe_load(open(ROOT / "configs/phase3_pfn.yaml", encoding="utf-8"))
    prior = PriorConfig.from_dict(yaml.safe_load(open(ROOT / cfg["prior_config"], encoding="utf-8"))["prior"])

    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    model = ReservingPFN(PFNConfig.from_dict(ck["model_cfg"]))
    model.load_state_dict(ck["model"])
    model.eval()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    val = synthetic_set(prior, 2000, cfg["synthetic_val"]["seed"])
    syn = (val["tokens"].float(), val["rel_ep"].float())
    obs, _meta = load_validation(ROOT / "data/processed")
    real = tuple(t.float() for t in inputs(obs))

    path = run / "reserving_pfn.onnx"
    torch.onnx.export(model, (syn[0][:4], syn[1][:4]), str(path), input_names=["tokens", "rel_log_ep"],
                      output_names=["logits"], opset_version=17,
                      dynamic_axes={"tokens": {0: "b"}, "rel_log_ep": {0: "b"}, "logits": {0: "b"}})
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def ort_run(x):
        return sess.run(None, {"tokens": x[0].numpy(), "rel_log_ep": x[1].numpy()})[0]

    out = {}
    for name, x in [("synthetic_2000", syn), ("validation_135", real)]:
        with torch.no_grad():
            ref = model(*x).numpy()
        got = ort_run(x)
        out[f"max_abs_dev_{name}"] = float(np.max(np.abs(got - ref)))
        if name.startswith("synthetic"):
            # what the deviation means downstream, and the float32 noise floor of PyTorch itself
            bar = load_bar(cfg)
            g, r = torch.as_tensor(got), torch.as_tensor(ref)
            out["synthetic_dev_probs"] = float((g.softmax(-1) - r.softmax(-1)).abs().max())
            out["synthetic_dev_mean"] = float((bar.mean(g) - bar.mean(r)).abs().max())
            for q in (0.5, 0.95, 0.995):
                out[f"synthetic_dev_q{q}"] = float((bar.quantile(g, q) - bar.quantile(r, q)).abs().max())
            out["synthetic_share_logits_dev_gt_tol"] = float(np.mean(np.abs(got - ref) > TOL))
            with torch.no_grad():
                b1 = torch.cat([model(x[0][k:k + 1], x[1][k:k + 1]) for k in range(len(x[0]))]).numpy()
            out["torch_noise_floor_batch1_vs_batched"] = float(np.max(np.abs(b1 - ref)))
    one = (syn[0][:1], syn[1][:1])
    b256 = (syn[0][:256], syn[1][:256])
    with torch.no_grad():
        out["torch_cpu_ms_per_triangle_b1"] = 1000 * timed(lambda: model(*one), 50)
        out["torch_cpu_ms_per_triangle_b256"] = 1000 * timed(lambda: model(*b256), 5) / 256
    out["onnx_cpu_ms_per_triangle_b1"] = 1000 * timed(lambda: ort_run(one), 50)
    out["onnx_cpu_ms_per_triangle_b256"] = 1000 * timed(lambda: ort_run(b256), 5) / 256
    out["onnx_file_mb"] = sum(f.stat().st_size for f in run.glob("reserving_pfn.onnx*")) / 2**20
    out["pass"] = all(v < TOL for k, v in out.items() if k.startswith("max_abs_dev"))
    out["run"] = str(run)
    out["n_params"] = model.n_params()
    out["onnxruntime"] = ort.__version__
    out["torch"] = torch.__version__
    (run / "onnx_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    if args.report:
        (ROOT / "reports/phase3_onnx_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
