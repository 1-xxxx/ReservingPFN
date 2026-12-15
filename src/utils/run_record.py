"""Per-run provenance record (AGENTS.md §1.2 rule 5).

Every run writes, under ``runs/<name>_<UTC timestamp>/``: the exact config used,
the git commit hash (with a dirty flag), library versions and device, and a log file.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import platform
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def git_state(repo: Path = REPO_ROOT) -> dict:
    def _git(*args: str) -> str:
        out = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)
        return out.stdout.strip() if out.returncode == 0 else ""

    commit = _git("rev-parse", "HEAD") or "NO_COMMIT"
    # dirty = uncommitted changes to tracked code or configs; generated outputs are excluded
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no", "--", ".",
                      ":(exclude)reports", ":(exclude)data/splits"))
    return {"commit": commit, "dirty": dirty}


def environment_info() -> dict:
    import numpy
    import pandas
    import torch

    from src.utils.device import describe_device, select_device

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "torch": torch.__version__,
        "auto_device": describe_device(select_device("auto")),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def start_run(name: str, config: dict, runs_dir: Path | None = None) -> tuple[Path, logging.Logger]:
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = (runs_dir or REPO_ROOT / "runs") / f"{name}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    meta = {"name": name, "started_utc": stamp, "git": git_state(), "environment": environment_info()}
    with open(run_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger = logging.getLogger(f"run.{name}.{stamp}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.info("run dir: %s", run_dir)
    logger.info("git: %s", meta["git"])
    logger.info("environment: %s", meta["environment"])
    return run_dir, logger


def write_manifest(run_dir: Path, files: list[Path]) -> None:
    """Record SHA-256 of every output file so later phases can prove they used these exact files."""
    rows = {str(p.relative_to(REPO_ROOT)).replace("\\", "/"): sha256_file(p) for p in sorted(files)}
    with open(run_dir / "outputs_sha256.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


def write_progress(run_dir: Path, done: int, total: int, started: float, stage: str = "") -> None:
    """Write ``run_dir/progress.txt`` (done/total, rate, ETA) and point ``runs/latest`` at the run.

    Long runs call this periodically so progress can be read with one command, e.g.
    ``ssh macstudio "cat ~/ReservingPFN/runs/latest/progress.txt"``.
    """
    import time

    now = time.time()
    elapsed = max(now - started, 1e-9)
    rate = done / elapsed
    eta = (total - done) / rate if rate > 0 else float("nan")
    finish = _dt.datetime.now() + _dt.timedelta(seconds=eta) if rate > 0 else None
    lines = [
        f"run      : {run_dir.name}",
        f"stage    : {stage}",
        f"progress : {done}/{total} ({100.0 * done / max(total, 1):.1f}%)",
        f"elapsed  : {elapsed / 60:.1f} min",
        f"rate     : {rate:.2f} per second",
        f"eta      : {'done' if done >= total else (finish.strftime('%Y-%m-%d %H:%M') if finish else 'unknown')} (local time of the machine)",
        f"updated  : {_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    ]
    tmp = run_dir / "progress.txt.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(run_dir / "progress.txt")
    latest = run_dir.parent / "latest"
    try:
        if latest.is_symlink() or latest.exists():
            if latest.is_symlink() and latest.resolve() == run_dir.resolve():
                return
            latest.unlink()
        latest.symlink_to(run_dir.name, target_is_directory=True)
    except OSError:  # e.g. Windows without symlink rights: leave a pointer file instead
        (run_dir.parent / "LATEST.txt").write_text(run_dir.name + "\n", encoding="utf-8")
