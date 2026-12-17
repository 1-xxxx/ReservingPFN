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
import dataclasses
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
from src.model.reserving_pfn import build_model, QUERY_AY, N_QUERIES, QUERY_NAMES, PFNConfig, ReservingPFN, mask_tokens, relative_log_ep, targets  # noqa: E402
from src.prior_engine.conjugate import ConjugateConfig, generate_conjugate  # noqa: E402
from src.prior_engine.generator import PriorConfig, generate  # noqa: E402
from src.utils.device import select_device  # noqa: E402
from src.utils.run_record import git_state, start_run, write_manifest, write_progress  # noqa: E402


def conjugate_sha(cfg_all: dict) -> str:
    return hashlib.sha256(json.dumps(cfg_all["conjugate_prior"], sort_keys=True).encode()).hexdigest()


def draw(prior, b: int, gen: torch.Generator):
    """One batch from the frozen prior, or from the conjugate check prior (Phase 4 reviewer item)."""
    return generate_conjugate(prior, b, gen) if isinstance(prior, ConjugateConfig) else generate(prior, b, gen)


def load_bar(cfg_all: dict, prior_sha: str | None = None) -> BarDistribution:
    z = np.load(ROOT / cfg_all["borders"]["out"])
    prior_sha = prior_sha or hashlib.sha256((ROOT / cfg_all["prior_config"]).read_bytes()).hexdigest()
    if str(z["prior_sha256"]) != prior_sha:
        raise SystemExit("bucket borders were not built from the current prior config: rerun scripts/build_borders.py")
    if tuple(z["query_names"]) != QUERY_NAMES:
        raise SystemExit("bucket borders are for a different query set")
    return BarDistribution(torch.as_tensor(z["edges"]), torch.as_tensor(z["tail_scale"]))


INCURRED_COLS = (5, 6, 7)  # inc_inc_lr, inc_cum_lr, case_lr: zeroed for the paid-only ablation


def paid_only_tokens(tok: torch.Tensor) -> torch.Tensor:
    tok = tok.clone()
    tok[..., list(INCURRED_COLS)] = 0.0
    return tok


def synthetic_set(prior: PriorConfig, n: int, seed: int, batch: int = 5000, paid_only: bool = False,
                  cold_start: tuple[int, int] | None = None) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    parts = [draw(prior, min(batch, n - k), gen) for k in range(0, n, batch)]
    tok = torch.cat([p.tokens for p in parts])
    if cold_start:
        m = cold_start_mask(len(tok), *cold_start, torch.Generator().manual_seed(seed + 1))
        ep, tr = torch.cat([p.ep for p in parts]), torch.cat([p.target_r for p in parts])
        tok, rel, y, qm = cold_start_view(tok, ep, tr, m)
        return {"tokens": tok, "rel_ep": rel, "y": y, "ay_mask": m, "qmask": qm}
    return {
        "tokens": paid_only_tokens(tok) if paid_only else tok,
        "rel_ep": torch.cat([relative_log_ep(p.ep) for p in parts]),
        "y": torch.cat([targets(p.target_r, p.target_r_total) for p in parts]),
    }


def weighted_loss(nll: torch.Tensor, total_weight: float, qmask: torch.Tensor | None = None) -> torch.Tensor:
    if qmask is None:
        return total_weight * nll[:, -1].mean() + (1.0 - total_weight) * nll[:, :-1].mean()
    qa = qmask[:, :-1].to(nll.dtype)
    return total_weight * nll[:, -1].mean() + (1.0 - total_weight) * (nll[:, :-1] * qa).sum() / qa.sum()


def cold_start_mask(b: int, k_min: int, k_max: int, gen: torch.Generator) -> torch.Tensor:
    """(b, 10) bool: keep the latest k accident years, k uniform on [k_min, k_max] (cold-start extension)."""
    k = torch.randint(k_min, k_max + 1, (b,), generator=gen)
    return torch.arange(10)[None, :] >= (10 - k)[:, None]


def cold_start_view(tokens, ep, target_r, m):
    """Masked tokens, relative premium, targets (total over retained years) and query mask."""
    tot = (target_r * ep * m).sum(1) / (ep * m).sum(1)
    qm = torch.cat([m[:, list(QUERY_AY)], torch.ones(len(m), 1, dtype=torch.bool)], dim=1)
    return mask_tokens(tokens, m), relative_log_ep(ep, m), targets(target_r, tot), qm


@torch.no_grad()
def evaluate(model, bar, data, device, batch: int = 2000) -> dict[str, float]:
    model.eval()
    nll, crps = [], []
    for k in range(0, len(data["y"]), batch):
        tok = data["tokens"][k:k + batch].to(device)
        rel = data["rel_ep"][k:k + batch].to(device)
        y = data["y"][k:k + batch].to(device)
        am = data["ay_mask"][k:k + batch].to(device) if "ay_mask" in data else None
        logits = model(tok, rel, ay_mask=am)
        nll.append(bar.nll(logits, y).cpu())
        crps.append(bar.crps(logits, y).cpu())
    model.train()
    nll, crps = torch.cat(nll), torch.cat(crps)
    qa = data["qmask"][:, :-1].float() if "qmask" in data else torch.ones_like(nll[:, :-1])
    out = {"val_nll_total": nll[:, -1].mean().item(), "val_nll_ay_mean": ((nll[:, :-1] * qa).sum() / qa.sum()).item(),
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
    ap.add_argument("--stage", choices=["3a", "3b"], default=None)
    ap.add_argument("--ablation", default=None, help="Phase 4 ablation name from the config (copies step3b)")
    ap.add_argument("--config", default="configs/phase3_pfn.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-steps", type=int, default=None, help="cap the number of steps (smoke tests)")
    args = ap.parse_args()

    cfg_all = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    if (args.stage is None) == (args.ablation is None):
        raise SystemExit("give exactly one of --stage and --ablation")
    prior = PriorConfig.from_dict(yaml.safe_load((ROOT / cfg_all["prior_config"]).read_text(encoding="utf-8"))["prior"])
    paid_only = False
    cold = None
    prior_sha = None
    if args.ablation:
        ab = dict(cfg_all["ablations"][args.ablation])
        if ab.pop("conjugate", False):
            prior = ConjugateConfig.from_dict(cfg_all["conjugate_prior"])
            prior_sha = conjugate_sha(cfg_all)
        if ab.get("prior_off"):
            prior = prior.mechanism_off(*ab.pop("prior_off"))
        if "case_basis" in ab:  # paper revision ablation (docs/paper_revision_plan.md)
            prior = dataclasses.replace(prior, case_basis=ab.pop("case_basis"))
        if "noise_probs" in ab:
            prior = dataclasses.replace(prior, noise_probs=tuple(ab.pop("noise_probs")))
        paid_only = bool(ab.pop("paid_only", False))
        cold = tuple(ab.pop("cold_start")) if "cold_start" in ab else None
        if "borders_out" in ab:
            cfg_all = {**cfg_all, "borders": {**cfg_all["borders"], "out": ab.pop("borders_out")}}
        st = {**cfg_all["step3b"], **ab}
        tag = f"phase4_ablation_{args.ablation}"
    else:
        st = cfg_all[f"step{args.stage}"]
        if args.stage == "3b" and not st.get("enabled", False):
            raise SystemExit("Step 3B is locked until Jingxi replies APPROVE PHASE 3A -> RUN FULL PRETRAINING")
        tag = f"phase3_{args.stage}"
    smoke = args.max_steps is not None
    run_dir, log = start_run(f"{tag}{'_smoke' if smoke else ''}", {**cfg_all, "stage": args.stage, "ablation": args.ablation,
                                                               "prior_used": dataclasses.asdict(prior), "paid_only": paid_only,
                                                               "max_steps": args.max_steps})
    device = select_device(args.device)
    log.info("device %s; git %s", device, git_state())

    bar = load_bar(cfg_all, prior_sha).to(device)
    torch.manual_seed(int(st["init_seed"]))
    model_cfg = PFNConfig.from_dict(st["model"])
    model = build_model(model_cfg).to(device)
    log.info("model %s, %d parameters", model_cfg.to_dict(), model.n_params())
    opt = torch.optim.AdamW(model.parameters(), lr=st["lr"], weight_decay=st["weight_decay"])

    sv = cfg_all["synthetic_val"]
    val = synthetic_set(prior, 2000 if smoke else int(sv["n"]), int(sv["seed"]), paid_only=paid_only, cold_start=cold)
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
        batch = draw(prior, b, gen)
        tok = paid_only_tokens(batch.tokens) if paid_only else batch.tokens
        am = qm = None
        if cold:
            am = cold_start_mask(b, *cold, gen)
            tok, rel, y, qm = cold_start_view(tok, batch.ep, batch.target_r, am)
            am, qm = am.to(device), qm.to(device)
        else:
            rel = relative_log_ep(batch.ep)
            y = targets(batch.target_r, batch.target_r_total)
        tok, rel, y = tok.to(device), rel.to(device), y.to(device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, n_steps, st["lr"], st["warmup_frac"])
        nll = bar.nll(model(tok, rel, ay_mask=am), y)
        loss = weighted_loss(nll, total_w, qm)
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
                        "triangles": (step + 1) * b, "val": ev, "stage": args.stage, "ablation": args.ablation,
                        "paid_only": paid_only, "cold_start": cold}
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
    summary = {"stage": args.stage, "ablation": args.ablation, "paid_only": paid_only, "steps": n_steps, "triangles": n_steps * b, "best_val_loss": best[0],
               "best_step": best[1], "seconds": time.time() - t0, "device": str(device), "n_params": model.n_params()}
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_manifest(run_dir, [metrics_path, run_dir / "train_summary.json", run_dir / "best.pt", run_dir / "last.pt"])
    log.info("done: %s", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
