"""Phase 0 entry point: build the frozen, leakage-isolated Schedule P dataset.

Usage:  uv run python scripts/run_phase0.py [--config configs/phase0_data.yaml] [--allow-split-change]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.download_schedule_p import read_sums, verify  # noqa: E402
from src.data.phase0_report import exclusion_list, render_audit_samples, render_summary  # noqa: E402
from src.data.pipeline import Phase0Config, build_phase0_dataset, save_processed, split_table  # noqa: E402
from src.utils.device import configure_torch_defaults, select_device  # noqa: E402
from src.utils.run_record import start_run, write_manifest  # noqa: E402
from src.utils.seed import set_global_seed  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase0_data.yaml")
    ap.add_argument("--allow-split-change", action="store_true",
                    help="overwrite a committed split file that differs (requires a new Phase 0 review)")
    args = ap.parse_args()

    raw_cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    set_global_seed(int(raw_cfg["seed"]))
    configure_torch_defaults()
    run_dir, log = start_run("phase0", raw_cfg)
    log.info("device (auto): %s", select_device(raw_cfg.get("device", "auto")))

    expected = read_sums()
    if not expected:
        raise SystemExit("data/raw/SHA256SUMS.txt missing: run scripts/download_schedule_p.py first")
    problems = verify(expected)
    if problems:
        raise SystemExit(f"raw data check failed: {problems}")
    log.info("raw files verified against SHA256SUMS.txt (%d files)", len(expected))

    cfg = Phase0Config.from_dict(raw_cfg, ROOT)
    ds = build_phase0_dataset(cfg)
    log.info("companies: %d rows, retained %d", len(ds.companies), int((ds.companies.status == "retained").sum()))

    split_df = split_table(ds.split)
    if cfg.split_file.exists():
        frozen = pd.read_csv(cfg.split_file)
        same = frozen.reset_index(drop=True).equals(split_df.reset_index(drop=True))
        if not same and not args.allow_split_change:
            raise SystemExit(f"split differs from frozen {cfg.split_file}; refusing to overwrite")
        log.info("split file %s: %s", cfg.split_file, "unchanged" if same else "OVERWRITTEN")
    cfg.split_file.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(cfg.split_file, index=False)

    written = save_processed(ds, cfg)
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    excl = exclusion_list(ds)
    excl.to_csv(reports / "phase0_exclusions.csv", index=False)

    import json

    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    meta["run_dir"] = str(run_dir.relative_to(ROOT)).replace("\\", "/")
    summary = render_summary(ds, cfg, meta, expected)
    (reports / "phase0_data_summary.md").write_text(summary, encoding="utf-8")
    primary = cfg.vintages[0]
    samples = render_audit_samples(ds, cfg, [(primary, "ppauto"), (primary, "wkcomp"), (primary, "medmal")],
                                   first_ay=1988 if primary == "cas_1988_1997" else 1998)
    (reports / "phase0_audit_samples.md").write_text(samples, encoding="utf-8")

    outputs = written + [cfg.split_file, reports / "phase0_exclusions.csv", reports / "phase0_data_summary.md",
                         reports / "phase0_audit_samples.md"]
    write_manifest(run_dir, outputs)
    log.info("excluded %d company-line records; reports written to %s", len(excl), reports)
    return 0


if __name__ == "__main__":
    sys.exit(main())
