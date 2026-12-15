"""Phase 1 entry point: run the five actuarial baselines on the frozen Phase 0 data.

Usage:  uv run python scripts/run_phase1.py [--config configs/phase1_baselines.yaml] [--limit N]
        uv run python scripts/run_phase1.py --rescore runs/phase1_<UTC>

Estimators see only observed (upper) triangles. Lower-triangle targets are loaded only
after all predictions are made and saved, for scoring. ``--limit`` runs a few companies per
line for a quick smoke test and writes nothing to reports/. ``--rescore`` recomputes the
metrics and reports from the predictions saved in an earlier run directory (no estimator is
run again).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines.base import ReservePrediction, Timer  # noqa: E402
from src.data.pipeline import Phase0Config, load_targets, observed_triangles  # noqa: E402
from src.data.schedule_p import LINES  # noqa: E402
from src.utils.device import configure_torch_defaults, select_device  # noqa: E402
from src.utils.run_record import start_run, write_manifest  # noqa: E402
from src.utils.seed import set_global_seed  # noqa: E402

PER_COMPANY = ("mack", "odp_bootstrap", "bf", "bayes_csr")
METHODS = PER_COMPANY + ("deep_triangle",)


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)


def _build_per_company(cfg: dict, seed: int, bf_priors: dict):
    from src.baselines.bayes_lognormal import BayesianCSR
    from src.baselines.bf import BornhuetterFerguson
    from src.baselines.chain_ladder import MackChainLadder
    from src.baselines.odp_bootstrap import OdpBootstrap

    m = cfg["methods"]
    return {
        "mack": MackChainLadder(n_samples=m["mack"]["n_samples"], seed=seed),
        "odp_bootstrap": OdpBootstrap(n_boot=m["odp_bootstrap"]["n_boot"], seed=seed),
        "bf": BornhuetterFerguson(bf_priors, n_boot=m["bf"]["n_boot"], seed=seed),
        "bayes_csr": BayesianCSR(seed=seed, **m["bayes_csr"]),
    }


def run_company(obs, cfg: dict, seed: int, bf_priors: dict) -> list[ReservePrediction]:
    methods = _build_per_company(cfg, seed, bf_priors)
    out = []
    for name in PER_COMPANY:
        with Timer() as t:
            p = methods[name].predict(obs)
        p.seconds = t.seconds
        out.append(p)
    return out


def save_predictions(preds: list[ReservePrediction], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = max(len(p.total_samples) for p in preds)
    samples = np.full((len(preds), n), np.nan, dtype=np.float64)
    for k, p in enumerate(preds):
        samples[k, : len(p.total_samples)] = p.total_samples
    np.savez_compressed(
        path,
        grcode=np.array([p.grcode for p in preds], dtype=np.int64),
        point=np.array([p.point for p in preds]),
        ay_point=np.stack([p.ay_point for p in preds]),
        total_samples=samples,
        status=np.array([p.status for p in preds]),
        note=np.array([p.note for p in preds]),
        seconds=np.array([p.seconds for p in preds]),
    )


def load_predictions(path: Path, method: str, vintage: str, line: str) -> list[ReservePrediction]:
    z = np.load(path, allow_pickle=False)
    out = []
    for k, g in enumerate(z["grcode"]):
        row = z["total_samples"][k]
        out.append(ReservePrediction(method, vintage, line, int(g), z["ay_point"][k], float(z["point"][k]),
                                     row[np.isfinite(row)], str(z["status"][k]), str(z["note"][k]),
                                     float(z["seconds"][k])))
    return out


def predict_all(cfg: dict, p0: Phase0Config, frozen: dict, seed: int, limit: int, run_dir: Path, log) -> dict:
    from src.baselines.bf import fit_bf_prior
    from src.baselines.deep_triangle import DeepTriangle, DeepTriangleConfig

    device = select_device(cfg.get("device", "auto"))
    log.info("device: %s", device)
    side = {"bf_priors": {}, "deep_triangle": {}, "companies": {}}
    for vintage in cfg["vintages"]:
        observed, splits = {}, {}
        for line in LINES:
            obs, split = observed_triangles(p0.processed_dir, vintage, line)
            for o, s in zip(obs, split):
                if frozen[o.grcode] != s:
                    raise SystemExit(f"split label of GRCODE {o.grcode} differs from the frozen split")
            if limit:
                keep = [k for k in range(len(obs)) if split[k] == "validation"][: limit // 2 or 1]
                keep += [k for k in range(len(obs)) if split[k] == "test"][: limit - len(keep)]
                obs, split = [obs[k] for k in keep], split[keep]
            observed[line], splits[line] = obs, split
        side["companies"][vintage] = {line: [o.grcode for o in observed[line]] for line in LINES}
        peers = [o for line in LINES for o, s in zip(observed[line], splits[line]) if s == "validation"]
        assert cfg["peer_pool"] == "validation"
        assert all(frozen[p.grcode] == "validation" for p in peers), "peer pool must be validation companies only"
        log.info("%s: %d companies, %d validation peers", vintage, sum(len(v) for v in observed.values()), len(peers))

        bf_priors = {line: fit_bf_prior(peers, line) for line in LINES}
        side["bf_priors"][vintage] = {k: {"elr": v.elr, "log_sd": v.log_sd, "n_peers": v.n_peers} for k, v in bf_priors.items()}
        for line, pr in bf_priors.items():
            log.info("BF prior %s %s: ELR=%.4f log_sd=%.3f (n=%d)", vintage, line, pr.elr, pr.log_sd, pr.n_peers)

        tasks = [(line, o) for line in LINES for o in observed[line]]
        results: dict[tuple[str, int], list[ReservePrediction]] = {}
        with cf.ProcessPoolExecutor(max_workers=int(cfg["n_workers"]), initializer=_worker_init) as pool:
            futs = {pool.submit(run_company, o, cfg, seed, bf_priors): (line, o.grcode) for line, o in tasks}
            for i, fut in enumerate(cf.as_completed(futs), 1):
                results[futs[fut]] = fut.result()
                if i % 25 == 0 or i == len(futs):
                    log.info("%s: per-company baselines %d/%d", vintage, i, len(futs))

        dt_cfg = DeepTriangleConfig(**cfg["methods"]["deep_triangle"], incurred_definition=p0.incurred_definition)
        dt = DeepTriangle(dt_cfg, device, seed=seed).fit(peers)
        side["deep_triangle"][vintage] = {"train_seconds": dt.train_seconds, "best_epochs": dt.best_epochs,
                                          "n_peers": len(peers), "n_sequences": dt.n_sequences}
        log.info("%s: DeepTriangle trained in %.1fs, epochs %s", vintage, dt.train_seconds, dt.best_epochs)
        for line in LINES:
            for o in observed[line]:
                with Timer() as t:
                    p = dt.predict(o)
                p.seconds = t.seconds
                results[(line, o.grcode)].append(p)

        for line in LINES:
            for m_idx, name in enumerate(METHODS):
                preds = [results[(line, o.grcode)][m_idx] for o in observed[line]]
                assert all(p.method == name for p in preds)
                save_predictions(preds, run_dir / "predictions" / vintage / line / f"{name}.npz")
    (run_dir / "side_info.json").write_text(json.dumps(side, indent=2), encoding="utf-8")
    return side


def score(cfg: dict, p0: Phase0Config, frozen: dict, side: dict, run_dir: Path):
    """The only place where lower-triangle targets are read: after every prediction is saved."""
    from src.eval.metrics import aggregate, company_metrics

    levels = tuple(cfg["metrics"]["levels"])
    rows = []
    for vintage in cfg["vintages"]:
        for line in LINES:
            tg = load_targets(p0.processed_dir, vintage, line)
            idx = {int(g): k for k, g in enumerate(tg["grcode"])}
            obs_ep = {o.grcode: o.ep_net.sum() for o in observed_triangles(p0.processed_dir, vintage, line)[0]}
            for name in METHODS:
                preds = load_predictions(run_dir / "predictions" / vintage / line / f"{name}.npz", name, vintage, line)
                assert [p.grcode for p in preds] == side["companies"][vintage][line]
                for p in preds:
                    k = idx[p.grcode]
                    m = company_metrics(p.point, p.total_samples, float(tg["reserve_total"][k]),
                                        float(obs_ep[p.grcode]), levels)
                    rows.append({"vintage": vintage, "line": line, "split": frozen[p.grcode], "method": name,
                                 "grcode": p.grcode, "status": p.status, "note": p.note, "seconds": p.seconds, **m})
    company = pd.DataFrame(rows)
    by_line = aggregate(company, ["vintage", "split", "line", "method"], levels)
    pooled = aggregate(company, ["vintage", "split", "method"], levels)
    pooled.insert(2, "line", "all")
    return company, pd.concat([by_line, pooled], ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1_baselines.yaml")
    ap.add_argument("--limit", type=int, default=0, help="companies per (vintage, line) for a smoke run")
    ap.add_argument("--rescore", default="", help="run directory whose saved predictions are scored again")
    args = ap.parse_args()

    if args.rescore:
        run_dir = (ROOT / args.rescore).resolve()
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        limit = 0 if "_smoke" not in run_dir.name else 1
    else:
        cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
        limit = args.limit
    p0 = Phase0Config.from_dict(yaml.safe_load((ROOT / cfg["phase0_config"]).read_text(encoding="utf-8")), ROOT)
    seed = int(cfg["seed"])
    frozen = pd.read_csv(p0.split_file).set_index("grcode")["split"].to_dict()

    if args.rescore:
        import logging

        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        log = logging.getLogger("phase1")
        side = json.loads((run_dir / "side_info.json").read_text(encoding="utf-8"))
        log.info("rescoring saved predictions in %s", run_dir)
    else:
        set_global_seed(seed)
        configure_torch_defaults()
        run_dir, log = start_run("phase1" + ("_smoke" if limit else ""), cfg)
        side = predict_all(cfg, p0, frozen, seed, limit, run_dir, log)

    company, summary = score(cfg, p0, frozen, side, run_dir)
    company.to_csv(run_dir / "company_metrics.csv", index=False)
    summary.to_csv(run_dir / "summary.csv", index=False)

    outputs = [run_dir / "company_metrics.csv", run_dir / "summary.csv", run_dir / "side_info.json"]
    if not limit:
        reports = ROOT / "reports"
        summary.to_csv(reports / "phase1_baselines_summary.csv", index=False)
        company.to_csv(reports / "phase1_company_metrics.csv", index=False)
        from src.eval.phase1_report import render_phase1_report

        meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
        meta["run_dir"] = str(run_dir.relative_to(ROOT)).replace("\\", "/")
        (reports / "phase1_baselines_report.md").write_text(
            render_phase1_report(summary, company, side, cfg, meta), encoding="utf-8")
        outputs += [reports / "phase1_baselines_summary.csv", reports / "phase1_company_metrics.csv",
                    reports / "phase1_baselines_report.md"]
    outputs += sorted((run_dir / "predictions").rglob("*.npz"))
    write_manifest(run_dir, outputs)
    log.info("done: %d company-method rows", len(company))
    return 0


if __name__ == "__main__":
    sys.exit(main())
