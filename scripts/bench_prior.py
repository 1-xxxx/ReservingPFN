"""Phase 2 throughput benchmark for the prior engine.

Measures synthetic triangles per second for (a) CPU generation alone and (b) CPU generation plus
the transfer of the whole PriorBatch to the training device (cuda / mps / cpu, chosen by
select_device("auto")). Uses synthetic data only (rule R2: no company data at all).

    uv run python scripts/bench_prior.py              # writes runs/phase2_bench_<stamp>/
    uv run python scripts/bench_prior.py --report     # also writes reports/phase2_throughput.md
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.prior_engine.generator import PriorConfig, generate  # noqa: E402
from src.utils.device import select_device  # noqa: E402
from src.utils.run_record import environment_info, start_run, write_manifest  # noqa: E402

TARGET = 2000.0


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def bench(cfg: PriorConfig, batch_size: int, n_batches: int, device: torch.device | None, seed: int) -> float:
    gen = torch.Generator().manual_seed(seed)
    for _ in range(2):  # warm-up (allocator, MPS kernels)
        out = generate(cfg, batch_size, gen)
        if device is not None:
            out.to(device)
    if device is not None:
        _sync(device)
    t0 = time.perf_counter()
    n = 0
    for _ in range(n_batches):
        out = generate(cfg, batch_size, gen)
        if device is not None:
            out = out.to(device)
        n += len(out)
    if device is not None:
        _sync(device)
    return n / (time.perf_counter() - t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase2_prior.yaml")
    ap.add_argument("--report", action="store_true", help="write reports/phase2_throughput.md")
    args = ap.parse_args()

    cfg_all = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    cfg = PriorConfig.from_dict(cfg_all["prior"])
    bcfg = cfg_all["bench"]
    run_dir, log = start_run("phase2_bench", cfg_all)
    device = select_device("auto")
    threads = torch.get_num_threads()
    log.info("device %s, torch threads %d", device, threads)

    rows = []
    for b in bcfg["batch_sizes"]:
        cpu_rate = bench(cfg, b, bcfg["n_batches"], None, cfg_all["seed"])
        dev_rate = bench(cfg, b, bcfg["n_batches"], device, cfg_all["seed"] + 1)
        rows.append({"batch_size": b, "cpu_generate_per_s": round(cpu_rate), f"generate_to_{device.type}_per_s": round(dev_rate)})
        log.info("B=%d: generate %.0f/s, generate+to(%s) %.0f/s", b, cpu_rate, device.type, dev_rate)

    env = environment_info()
    result = {"rows": rows, "device": str(device), "torch_threads": threads, "machine": platform.machine(),
              "processor": platform.processor(), "target_per_s": TARGET,
              "passes": all(min(v for k, v in r.items() if k != "batch_size") >= TARGET for r in rows), "env": env}
    out = run_dir / "throughput.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    files = [out]

    if args.report:
        dev_col = f"generate_to_{device.type}_per_s"
        lines = [
            "# Phase 2 先验生成器吞吐量",
            "",
            f"- 机器：{platform.node()}，{platform.platform()}，{platform.machine()}；torch {torch.__version__}，CPU 线程 {threads}",
            f"- 训练设备：`{device}`（生成在 CPU 上做，整批再搬到设备上）",
            f"- 配置：`{args.config}`；每个批量大小计时 {bcfg['n_batches']} 批（另有 2 批预热不计时）",
            f"- 目标：每秒至少 {TARGET:.0f} 个三角形；结果：{'达标' if result['passes'] else '未达标'}",
            "",
            f"| 批量大小 B | 仅生成（个/秒） | 生成并搬到 {device.type}（个/秒） |",
            "| --- | --- | --- |",
        ]
        lines += [f"| {r['batch_size']} | {r['cpu_generate_per_s']:,} | {r[dev_col]:,} |" for r in rows]
        lines += ["", f"运行目录：`{run_dir.relative_to(ROOT).as_posix()}`", ""]
        rep = ROOT / "reports/phase2_throughput.md"
        rep.write_text("\n".join(lines), encoding="utf-8")
        files.append(rep)
    write_manifest(run_dir, files)
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
