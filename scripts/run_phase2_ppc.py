"""Phase 2 prior predictive check: synthetic prior sample vs real UPPER triangles.

Usage:
    uv run python scripts/run_phase2_ppc.py            # design iteration: validation companies only
    uv run python scripts/run_phase2_ppc.py --final    # frozen prior vs all companies, writes reports/

Design discipline (docs/phase2_prior_design.md §2; docs/preregistration.md R2): while the prior
is being designed, only validation companies are compared. ``--final`` compares against every
company and is meant to run once, on a committed prior; it refuses to run on a dirty tree.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.pipeline import Phase0Config  # noqa: E402
from src.prior_engine.generator import FAMILIES, FLAG_NAMES, NOISES, PriorConfig, generate  # noqa: E402
from src.prior_engine.ppc import (  # noqa: E402
    LINES, SUMMARY, cell_stats, load_real, markdown_table, mask_upper, nearest_neighbour_check, summary_frame,
    support_table,
)
from src.prior_engine.ppc_plots import make_plots  # noqa: E402
from src.utils.run_record import git_state, start_run, write_manifest, write_progress  # noqa: E402
from src.utils.seed import set_global_seed  # noqa: E402


SPARSE_MAX_POSITIVE_CELLS = 27  # docs/preregistration.md R3


def real_splits(final: bool) -> tuple[str, ...]:
    """Validation companies only, unless this is the single final run on the frozen prior."""
    return ("validation", "test") if final else ("validation",)


def sample_prior(cfg: PriorConfig, n: int, batch: int, seed: int, run_dir: Path | None, stage: str):
    gen = torch.Generator().manual_seed(seed)
    paid, inc, ep, flags, fam, noi, r_tot = [], [], [], [], [], [], []
    t0 = time.time()
    done = 0
    while done < n:
        b = generate(cfg, min(batch, n - done), gen)
        paid.append(b.paid_cum.numpy())
        inc.append(b.incurred_cum.numpy())
        ep.append(b.ep.numpy())
        flags.append(np.stack([b.flags[k].numpy() for k in FLAG_NAMES], axis=1))
        fam.append(b.family.numpy())
        noi.append(b.noise.numpy())
        r_tot.append(b.target_r_total.numpy())
        done += len(b)
        if run_dir is not None:
            write_progress(run_dir, done, n, t0, stage)
    return {
        "paid": np.concatenate(paid), "inc": np.concatenate(inc), "ep": np.concatenate(ep),
        "flags": np.concatenate(flags), "family": np.concatenate(fam), "noise": np.concatenate(noi),
        "r_total": np.concatenate(r_tot),
    }


def _fmt_matrix(a: np.ndarray) -> str:
    head = "| AY \\ lag | " + " | ".join(str(j) for j in range(1, 11)) + " |"
    sep = "| --- " * 11 + "|"
    rows = [f"| {i + 1} | " + " | ".join(f"{v:.3f}" for v in a[i]) + " |" for i in range(10)]
    return "\n".join([head, sep, *rows])


def samples_markdown(s: dict, idx: np.ndarray) -> str:
    out = ["# Phase 2 合成三角形抽样（供物理一致性审计）", "",
           "随机抽取（固定种子，不挑选）。金额为损失率（除以本事故年保费 EP_i），完整方阵；"
           "粗体分隔线以上（i + j ≤ 11）是模型能看到的上三角，以下是目标所在的下三角。", ""]
    for n, k in enumerate(idx, 1):
        on = [FLAG_NAMES[j] for j in range(len(FLAG_NAMES)) if s["flags"][k, j]]
        out += [f"## 样本 {n}（序号 {k}）", "",
                f"- 发展曲线族：{FAMILIES[s['family'][k]]}；方差结构：{NOISES[s['noise'][k]]}；启用的机制：{', '.join(on) or '无'}",
                f"- 保费 EP_i（千美元）：{', '.join(f'{v:,.0f}' for v in s['ep'][k])}",
                f"- 目标总准备金率 r_total = {s['r_total'][k]:.4f}", "",
                "累计已付损失率：", "", _fmt_matrix(s["paid"][k]), "",
                "累计已报案（case incurred）损失率：", "", _fmt_matrix(s["inc"][k]), ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase2_prior.yaml")
    ap.add_argument("--final", action="store_true", help="compare against all companies (run once, frozen prior)")
    args = ap.parse_args()

    cfg_all = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    seed = int(cfg_all["seed"])
    set_global_seed(seed)
    prior = PriorConfig.from_dict(cfg_all["prior"])
    if args.final and git_state()["dirty"]:
        raise SystemExit("--final needs a committed prior: commit configs and code first")

    splits = real_splits(args.final)
    assert args.final or splits == ("validation",), "design iterations must not read test companies (R2)"
    run_dir, log = start_run("phase2_ppc_final" if args.final else "phase2_ppc", {**cfg_all, "real_splits": list(splits)})
    log.info("real companies compared: %s", splits)

    n_syn = int(cfg_all["ppc"]["n_synthetic"])
    batch = int(cfg_all["ppc"]["batch_size"])
    syn = sample_prior(prior, n_syn, batch, seed, run_dir, "synthetic sample")
    ref = sample_prior(prior, 2000, batch, seed + 1, None, "held-out synthetic")
    log.info("synthetic: %d triangles (+2000 held out for the nearest-neighbour reference)", n_syn)

    p0_cfg = yaml.safe_load((ROOT / "configs/phase0_data.yaml").read_text(encoding="utf-8"))
    p0 = Phase0Config.from_dict(p0_cfg, ROOT)
    real_paid, real_inc, meta = load_real(p0.processed_dir, splits)
    log.info("real upper triangles: %d (%s)", len(meta), meta.groupby("split").size().to_dict())

    syn_paid, syn_inc = mask_upper(syn["paid"]), mask_upper(syn["inc"])
    syn_cells, real_cells = cell_stats(syn_paid, syn_inc), cell_stats(real_paid, real_inc)
    syn_sum, real_sum = summary_frame(syn_paid, syn_inc), summary_frame(real_paid, real_inc)
    ref_sum = summary_frame(mask_upper(ref["paid"]), mask_upper(ref["inc"]))

    # pre-registered stratum R3: positive cumulative-paid upper cells <= 27 (sparse) vs > 27
    n_pos = np.sum(real_paid > 0, axis=(1, 2))
    sparse = n_pos <= SPARSE_MAX_POSITIVE_CELLS
    scopes = [("all lines", np.ones(len(meta), bool)),
              ("R3 sparse (<=27)", sparse), ("R3 non-sparse (>27)", ~sparse)]
    if args.final:
        scopes += [(f"split {s}", (meta["split"] == s).to_numpy()) for s in splits]
    scopes += [(ln, (meta["line"] == ln).to_numpy()) for ln in LINES]

    tables = []
    for scope, sel in scopes:
        if not sel.any():
            continue
        t = support_table(real_sum[sel].reset_index(drop=True), syn_sum)
        t.insert(0, "scope", scope)
        tables.append(t)
    support = pd.concat(tables, ignore_index=True)
    nn = nearest_neighbour_check(real_sum, syn_sum, ref_sum)
    nn_line = {name: float(np.mean(nn["d_real"][sel] > nn["threshold_p99"])) for name, sel in scopes[1:] if sel.any()}
    log.info("nearest neighbour: real beyond synthetic p99 = %.3f, median ratio = %.2f",
             nn["real_beyond_p99"], nn["median_ratio"])

    tag = "all companies" if args.final else "validation companies"
    out_dir = ROOT / "reports" / "phase2_ppc_plots" if args.final else run_dir / "ppc"
    files = make_plots(out_dir, syn_cells, real_cells, meta, syn_sum, real_sum, nn, tag)
    support.to_csv(run_dir / "support_table.csv", index=False)
    real_sum.assign(**meta).to_csv(run_dir / "real_summary.csv", index=False)
    syn_sum.to_csv(run_dir / "synthetic_summary.csv", index=False)

    pick = np.random.default_rng(seed).choice(n_syn, size=5, replace=False)
    md = samples_markdown(syn, pick)
    (run_dir / "synthetic_samples.md").write_text(md, encoding="utf-8")

    mech = pd.Series(syn["flags"].mean(axis=0), index=FLAG_NAMES)
    lines = [f"# PPC 摘要（{tag}）", "", f"- 运行目录：`{run_dir.relative_to(ROOT).as_posix()}`；合成样本 {n_syn} 个；真实上三角 {len(meta)} 个",
             f"- 最近邻检验：真实三角形落在合成样本 99% 距离之外的比例 = {nn['real_beyond_p99']:.3f}（理想约 0.01）；"
             f"真实/合成最近邻距离中位数之比 = {nn['median_ratio']:.2f}（理想约 1）",
             "- 分组的最近邻超界比例（R3 稀疏分层、折别、险种）：" + "，".join(f"{k} {v:.3f}" for k, v in nn_line.items()),
             f"- R3 分层样本量：稀疏 {int(sparse.sum())}，非稀疏 {int((~sparse).sum())}",
             "- 机制启用比例：" + "，".join(f"{k} {v:.2f}" for k, v in mech.items()), "",
             "## 支撑集表", "",
             "real_inside_syn_1_99：真实统计量落在合成分布 1%–99% 区间内的比例（低 = 先验太窄）；"
             "syn_outside_real_range：合成统计量超出真实数据全范围的比例（高 = 先验太宽）。", "",
             markdown_table(support)]
    summary_md = "\n".join(lines) + "\n"
    (run_dir / "ppc_summary.md").write_text(summary_md, encoding="utf-8")
    written = files + [run_dir / "support_table.csv", run_dir / "ppc_summary.md", run_dir / "synthetic_samples.md"]
    if args.final:
        (ROOT / "reports" / "phase2_ppc_summary.md").write_text(summary_md, encoding="utf-8")
        support.to_csv(ROOT / "reports" / "phase2_ppc_support.csv", index=False)
        (ROOT / "reports" / "phase2_synthetic_samples.md").write_text(md, encoding="utf-8")
        written += [ROOT / "reports" / n for n in ("phase2_ppc_summary.md", "phase2_ppc_support.csv", "phase2_synthetic_samples.md")]
    write_manifest(run_dir, written)
    print(f"PPC summary: {run_dir / 'ppc_summary.md'}")


if __name__ == "__main__":
    main()
