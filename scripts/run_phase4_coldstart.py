"""Phase 4 boundary 1: cold start, with the extension model (variable-length cold-start version).

Design in docs/phase4_plan.md (boundary 1). Real triangles are truncated to their latest k = 4 and 5 accident
years; the target is the reserve of those years over their premium. The extension model was trained on frozen-
prior synthetic data only. Predictions are saved before any target is read. Comparators: BF and chain ladder,
both with own development factors where the truncated triangle can estimate them and validation-peer factors
elsewhere. Usage: python scripts/run_phase4_coldstart.py --run runs/phase4_ablation_coldstart_5m_...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_pfn_validation import md_table, metrics_rows  # noqa: E402
from scripts.run_phase4_test import load_all  # noqa: E402
from scripts.train_pfn import load_bar  # noqa: E402
from src.baselines.bf import fit_bf_prior  # noqa: E402
from src.data.pipeline import Phase0Config, load_targets  # noqa: E402
from src.data.schedule_p import extract_features  # noqa: E402
from src.eval.calibration import ScaledBar, fit_scale  # noqa: E402
from src.eval.metrics import company_metrics  # noqa: E402
from src.model.reserving_pfn import PFNConfig, ReservingPFN, mask_tokens, relative_log_ep  # noqa: E402

KS = (4, 5)
N = 10
LATEST = N - 1 - np.arange(N)


def peer_factors(peers) -> np.ndarray:
    num, den = np.zeros(N - 1), np.zeros(N - 1)
    for p in peers:
        c = np.asarray(p.paid_cum, float)
        for j in range(N - 1):
            ok = np.isfinite(c[:, j]) & np.isfinite(c[:, j + 1])
            num[j] += c[ok, j + 1].sum()
            den[j] += c[ok, j].sum()
    return np.where(den > 0, num / np.where(den > 0, den, 1), 1.0)


def mixed_factors(cum: np.ndarray, k: int, peer: np.ndarray) -> tuple[np.ndarray, int]:
    f, own = peer.copy(), 0
    rows = np.arange(N - k, N)
    for j in range(N - 1):
        r = rows[(rows <= N - 2 - j)]
        if r.size == 0:
            continue
        a, b = cum[r, j], cum[r, j + 1]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.any() and a[ok].sum() > 0:
            f[j] = b[ok].sum() / a[ok].sum()
            own += 1
    return f, own


def load_coldstart_model(run: Path) -> tuple[ReservingPFN, dict]:
    ck = torch.load(run / "best.pt" if run.is_dir() else run, map_location="cpu", weights_only=False)
    assert ck.get("cold_start") is not None, "not a cold-start checkpoint"
    model = ReservingPFN(PFNConfig.from_dict(ck["model_cfg"]))
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def retained_mask(n: int, k: int) -> torch.Tensor:
    """(n, 10) mask of the latest k accident years."""
    return (torch.arange(N)[None, :] >= N - k).expand(n, -1)


def predict_k(model: ReservingPFN, tok_full: torch.Tensor, ep: torch.Tensor, k: int) -> torch.Tensor:
    """Extension-model logits when only the latest k accident years are observed. Older years are hidden as
    attention keys, their features are zeroed, and the relative premium uses the retained years only."""
    m = retained_mask(len(ep), k)
    tok, rel = mask_tokens(tok_full, m), relative_log_ep(ep, m)
    with torch.no_grad():
        return torch.cat([model(tok[i:i + 256], rel[i:i + 256], ay_mask=m[i:i + 256]) for i in range(0, len(ep), 256)])


def retained_target(reserve: np.ndarray, ep_net: np.ndarray, k: int) -> float:
    """Target of every method: reserve of the retained accident years over their premium."""
    return float(np.nansum(reserve[N - k:]) / np.nansum(ep_net[N - k:]))


def comparator_points(o, k: int, pf: np.ndarray, prior) -> dict:
    """Chain ladder with peer tail and BF on the latest k accident years of one observed triangle. Reads only
    the retained rows of the company's upper triangle and their premium; factors that the retained rows cannot
    estimate come from validation peers (pf)."""
    cum = np.asarray(o.paid_cum, float)
    f, n_own = mixed_factors(cum, k, pf)
    rows_k = np.arange(N - k, N)
    cdf = np.array([np.prod(f[LATEST[a]:]) for a in rows_k])
    lat = np.nan_to_num(cum[rows_k, LATEST[rows_k]])
    e = np.asarray(o.ep_net, float)[rows_k]
    unrep = np.where(cdf > 0, 1.0 - 1.0 / np.where(cdf > 0, cdf, 1), 0.0)
    return {"cl": float(np.sum(lat * (cdf - 1.0))), "bf": float(np.sum(prior.elr * e * unrep)),
            "bf_exposure": np.sum(e * unrep), "ep_k": e.sum(), "own_factors": n_own}


def validation_peers(obs, meta, vintage: str, line: str) -> list:
    """Peers for the cold-start comparators: validation companies of the same vintage and line (upper triangles)."""
    return [o for o, sp in zip(obs, meta.split) if sp == "validation" and o.vintage == vintage and o.line == line]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory with best.pt, or a checkpoint file")
    ap.add_argument("--smoke", action="store_true", help="validation companies only (R2)")
    ap.add_argument("--rescore", action="store_true", help="predict again, report the deviation, score the committed predictions")
    args = ap.parse_args()
    run = Path(args.run)
    cfg = yaml.safe_load((ROOT / "configs/phase3_pfn.yaml").read_text(encoding="utf-8"))
    ab = cfg["ablations"]["coldstart_5m"]
    bar = load_bar({**cfg, "borders": {**cfg["borders"], "out": ab["borders_out"]}})
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8")), ROOT)
    out = ROOT / ("runs/phase4_coldstart_smoke" if args.smoke else "reports/phase4")
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "coldstart_predictions.npz"

    obs, meta = load_all(p0.processed_dir)
    if args.smoke:
        keep = (meta.split == "validation").to_numpy()
        obs = [o for o, kk in zip(obs, keep) if kk]
        meta = meta[keep].reset_index(drop=True)
        assert set(meta.split) == {"validation"}  # R2
    model, ck = load_coldstart_model(run)

    tok_full = torch.as_tensor(np.stack([extract_features(o) for o in obs]), dtype=torch.float32)
    ep = torch.as_tensor(np.stack([o.ep_net for o in obs]), dtype=torch.float32)
    logits, metas = [], []
    for k in KS:
        logits.append(predict_k(model, tok_full, ep, k))
        metas.append(meta.assign(k=k))
    logits = torch.cat(logits)
    meta_k = pd.concat(metas, ignore_index=True)
    if args.rescore:
        z = np.load(pred_path, allow_pickle=True)
        assert (z["grcode"] == meta_k.grcode.to_numpy()).all() and (z["k"] == meta_k.k.to_numpy()).all()
        print(f"cold-start model: max |logit - committed| = {float(np.max(np.abs(logits.numpy() - z['logits']))):.2e}", flush=True)
        logits = torch.as_tensor(z["logits"])
    else:
        np.savez_compressed(pred_path, logits=logits.numpy(), k=meta_k.k.to_numpy(), grcode=meta_k.grcode.to_numpy(),
                            vintage=meta_k.vintage.to_numpy(), line=meta_k.line.to_numpy(), split=meta_k.split.to_numpy())
        print("saved cold-start predictions before reading targets:", pred_path, flush=True)

    # targets: reserve of the retained accident years over their premium
    y = np.empty(len(meta_k))
    for (v, ln), grp in meta_k.groupby(["vintage", "line"], sort=False):
        t = load_targets(p0.processed_dir, v, ln)
        pos = {int(g): n for n, g in enumerate(t["grcode"])}
        for i in grp.index:
            n, k = pos[int(meta_k.at[i, "grcode"])], int(meta_k.at[i, "k"])
            y[i] = retained_target(t["reserve"][n], obs[i % len(obs)].ep_net, k)

    val = (meta_k.split == "validation").to_numpy()
    s, _ = fit_scale(bar, logits[val], y[val])
    rows = []
    for name, b in [("coldstart_pfn", bar), ("coldstart_pfn_r8", ScaledBar(bar, s))]:
        rows.append(pd.concat([meta_k, pd.DataFrame(metrics_rows(b, logits, y, "median"))], axis=1).assign(method=name))

    # comparators
    rng = np.random.default_rng(20261253)
    base = []
    for v in meta_k.vintage.unique():
        for ln in meta_k.line.unique():
            lp = validation_peers(obs, meta, v, ln)
            pf, prior = peer_factors(lp), fit_bf_prior(lp, ln)
            for i in meta_k.index[(meta_k.vintage == v) & (meta_k.line == ln)]:
                o, k = obs[i % len(obs)], int(meta_k.at[i, "k"])
                c = comparator_points(o, k, pf, prior)
                elr = prior.elr * np.exp(prior.log_sd * rng.standard_normal(4000))
                bf_s = elr * c["bf_exposure"]
                yy = y[i] * c["ep_k"]
                for name, pt, smp in [("coldstart_cl_peer_tail", c["cl"], np.array([c["cl"]])), ("coldstart_bf", c["bf"], bf_s)]:
                    r = company_metrics(pt, smp, yy, c["ep_k"])
                    base.append({**meta_k.loc[i].to_dict(), **r, "method": name, "own_factors": c["own_factors"]})
    allm = pd.concat(rows + [pd.DataFrame(base)], ignore_index=True)
    allm.to_csv(out / "coldstart_company_metrics.csv", index=False)
    t = allm.groupby(["split", "k", "method"], sort=False).agg(
        n=("crps", "size"), rre_mean=("rre", "mean"), rre_median=("rre", "median"), bias=("error", "mean"),
        mdape=("ape", lambda x: 100 * x.median()), crps_mean=("crps", "mean"), crps_median=("crps", "median"),
        cover_90=("cover_90", "mean"), cover_95=("cover_95", "mean"), width_95=("width_95", "mean")).reset_index()
    t.to_csv(out / "table_coldstart.csv", index=False)
    info = {"run": run.as_posix(), "triangles": ck["triangles"], "step": ck["step"], "s_own_validation": s,
            "cold_start_range": ck["cold_start"]}
    (out / "coldstart_meta.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    md = ["# 边界 1：冷启动（扩展模型，变长冷启动版；自动生成）", "",
          f"- 扩展模型：`{info['run']}`，{info['triangles']:,} 个合成三角形；放宽系数（验证集截断三角形上拟合）s = {s}",
          "- 链梯法 + 同业尾部只有点估计，CRPS 按点质量计算；BF 的分布只含 ELR 不确定性。", "", md_table(t), ""]
    (out / "coldstart.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
