"""Train ReservingPFN on streamed synthetic triangles from the frozen Phase 2 prior.

    uv run python scripts/train_pfn.py --stage 3a                 # Step 3A MVP
    uv run python scripts/train_pfn.py --stage 3a --max-steps 20  # smoke test (synthetic only)
    uv run python scripts/train_pfn.py --stage 3b                 # refused until step3b.enabled

Only synthetic data is read: no company file is opened (rules R1, R2). Every batch is freshly
generated and never reused. Checkpoints are selected on a fixed synthetic validation set only
(Phase 3 design review, item 3). Progress: runs/latest/progress.txt.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model.bar_distribution import BarDistribution  # noqa: E402
from src.model.reserving_pfn import N_QUERIES, QUERY_NAMES, PFNConfig, ReservingPFN, relative_log_ep, targets  # noqa: E402
from src.prior_engine.generator import PriorConfig, generate  # noqa: E402
from src.utils.device import select_device  # noqa: E402
from src.utils.run_record import git_state, start_run, write_manifest, write_progress  # noqa: E402


def load_bar(cfg_all: dict) -> BarDistribution:
    z = np.load(ROOT / cfg_all["borders"]["out"])
    prior_sha = hashlib.sha256((ROOT / cfg_all["prior_config"]).read_bytes()).hexdigest()
    if str(z["prior_sha256"]) != prior_sha:
        raise SystemExit("bucket borders were not built from the current prior config: rerun scripts/build_borders.py")
    if tuple(z["query_names"]) != QUERY_NAMES:
        raise SystemExit("bucket borders are for a different query set")
    return BarDistribution(torch.as_tensor(z["edges"]), torch.as_tensor(z["tail_scale"]))


def synthetic_set(prior: PriorConfig, n: int, seed: int, batch: int = 5000) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    parts = [generate(prior, min(batch, n - k), gen) for k in range(0, n, batch)]
    return {
        "tokens": torch.cat([p.tokens for p in parts]),
        "rel_ep": torch.cat([relative_log_ep(p.ep) for p in parts]),
        "y": torch.cat([targets(p.target_r, p.target_r_total) for p in parts]),
    }


def weighted_loss(nll: torch.Tensor, total_weight: float) -> torch.Tensor:
    return total_weight * nll[:, -1].mean() + (1.0 - total_weight) * nll[:, :-1].mean()


@torch.no_grad()
def evaluate(model, bar, data, device, batch: int = 2000) -> dict[str, float]:
    model.eval()
    nll, crps = [], []
    for k in range(0, len(data["y"]), batch):
        tok = data["tokens"][k:k + batch].to(device)
        rel = data["rel_ep"][k:k + batch].to(device)
        y = data["y"][k:k + batch].to(device)
        logits = model(tok, rel)
        nll.append(bar.nll(logits, y).cpu())
        crps.append(bar.crps(logits, y).cpu())
    model.train()
    nll, crps = torch.cat(nll), torch.cat(crps)
    out = {"val_nll_total": nll[:, -1].mean().item(), "val_nll_ay_mean": nll[:, :-1].mean().item(),
           "val_crps_total": crps[:, -1].mean().item()}
    out["val_loss"] = 0.5 * out["val_nll_total"] + 0.5 * out["val_nll_ay_mean"]
    return out


def lr_at(step: int, n_steps: int, base: float, warmup_frac: float) -> float:
    warm = max(1, int(round(warmup_frac * n_steps)))
    if step < warm:
        return base * (step + 1) / warm
    t = (step - warm) / max(1, n_steps - warm)
    return base * 0.5 * (1.0 + math.cos(math.pi * t))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["3a", "3b"], required=True)
    ap.add_argument("--config", default="configs/phase3_pfn.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-steps", type=int, default=None, help="cap the number of steps (smoke tests)")
    args = ap.parse_args()

    cfg_all = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    st = cfg_all[f"step{args.stage}"]
    if args.stage == "3b" and not st.get("enabled", False):
        raise SystemExit("Step 3B is locked until Jingxi replies APPROVE PHASE 3A -> RUN FULL PRETRAINING")
    prior = PriorConfig.from_dict(yaml.safe_load((ROOT / cfg_all["prior_config"]).read_text(encoding="utf-8"))["prior"])
    smoke = args.max_steps is not None
    run_dir, log = start_run(f"phase3_{args.stage}{'_smoke' if smoke else ''}", {**cfg_all, "stage": args.stage, "max_steps": args.max_steps})
    device = select_device(args.device)
    log.info("device %s; git %s", device, git_state())

    bar = load_bar(cfg_all).to(device)
    torch.manual_seed(int(st["init_seed"]))
    model_cfg = PFNConfig.from_dict(st["model"])
    model = ReservingPFN(model_cfg).to(device)
    log.info("model %s, %d parameters", model_cfg.to_dict(), model.n_params())
    opt = torch.optim.AdamW(model.parameters(), lr=st["lr"], weight_decay=st["weight_decay"])

    sv = cfg_all["synthetic_val"]
    val = synthetic_set(prior, 2000 if smoke else int(sv["n"]), int(sv["seed"]))
    b = int(st["batch_size"])
    n_steps = int(math.ceil(int(st["n_triangles"]) / b))
    if smoke:
        n_steps = min(n_steps, args.max_steps)
    total_w = float(cfg_all["loss"]["total_weight"])
    gen = torch.Generator().manual_seed(int(st["data_seed"]))
    eval_every = int(st["eval_every"])

    metrics_path = run_dir / "train_metrics.csv"
    fields = ["step", "triangles", "lr", "train_loss", "train_nll_total", "train_nll_ay_mean", "grad_norm", "seconds",
              "val_loss", "val_nll_total", "val_nll_ay_mean", "val_crps_total"]
    f = open(metrics_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    best = (float("inf"), -1)
    t0 = time.time()
    run_loss = []
    model.train()
    for step in range(n_steps):
        batch = generate(prior, b, gen)
        tok, rel = batch.tokens.to(device), relative_log_ep(batch.ep).to(device)
        y = targets(batch.target_r, batch.target_r_total).to(device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, n_steps, st["lr"], st["warmup_frac"])
        nll = bar.nll(model(tok, rel), y)
        loss = weighted_loss(nll, total_w)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), st["grad_clip"])
        opt.step()
        run_loss.append((loss.item(), nll[:, -1].mean().item(), nll[:, :-1].mean().item(), gn.item()))

        last = step == n_steps - 1
        if (step + 1) % eval_every == 0 or last or (step + 1) % 10 == 0:
            row = {"step": step + 1, "triangles": (step + 1) * b, "lr": opt.param_groups[0]["lr"],
                   "train_loss": np.mean([r[0] for r in run_loss]), "train_nll_total": np.mean([r[1] for r in run_loss]),
                   "train_nll_ay_mean": np.mean([r[2] for r in run_loss]), "grad_norm": np.mean([r[3] for r in run_loss]),
                   "seconds": time.time() - t0}
            run_loss = []
            if (step + 1) % eval_every == 0 or last:
                ev = evaluate(model, bar, val, device)
                row.update(ev)
                ckpt = {"model": model.state_dict(), "model_cfg": model_cfg.to_dict(), "step": step + 1,
                        "triangles": (step + 1) * b, "val": ev, "stage": args.stage}
                torch.save(ckpt, run_dir / "last.pt")
                if ev["val_loss"] < best[0]:
                    best = (ev["val_loss"], step + 1)
                    torch.save(ckpt, run_dir / "best.pt")
                log.info("step %d/%d: train %.4f, val %.4f (NLL total %.4f, AY %.4f, CRPS total %.5f), %.0f triangles/s",
                         step + 1, n_steps, row["train_loss"], ev["val_loss"], ev["val_nll_total"], ev["val_nll_ay_mean"],
                         ev["val_crps_total"], (step + 1) * b / (time.time() - t0))
            writer.writerow(row)
            f.flush()
            write_progress(run_dir, step + 1, n_steps, t0, f"training step {args.stage} (best val step {best[1]})")
    f.close()
    summary = {"stage": args.stage, "steps": n_steps, "triangles": n_steps * b, "best_val_loss": best[0],
               "best_step": best[1], "seconds": time.time() - t0, "device": str(device), "n_params": model.n_params()}
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_manifest(run_dir, [metrics_path, run_dir / "train_summary.json", run_dir / "best.pt", run_dir / "last.pt"])
    log.info("done: %s", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
