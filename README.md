# ReservingPFN

Prior-Data Fitted Network for non-life loss reserving: amortised Bayesian pre-training on
synthetic actuarial triangles, zero-shot posterior reserve distributions on the CAS / NAIC
Schedule P data. The project rules and phase gates are in `reservingpfn_agents.md`.

Current stage: **Phase 3 Step 3A HARD STOP** (MVP trained and checked on validation companies; audit in `reports/phase3a_audit_report.md`; Step 3B locked). Phases 0, 1 and 2 are approved; pre-registered evaluation rules are in `docs/preregistration.md`, Mac Studio setup in `docs/mac_studio_setup.md`.

## Setup (Windows, macOS or Linux)

```powershell
python -m pip install --user uv
python -m uv sync
python -m uv run python scripts/download_schedule_p.py   # downloads and verifies the CAS files
python -m uv run python scripts/run_phase0.py            # builds data/processed and reports/phase0_*
python -m uv run pytest                                  # all tests, incl. tests/test_no_leakage.py
```

Python 3.12 is pinned in `.python-version`; exact package versions are in `uv.lock`.
Compute device is chosen automatically in the order CUDA, Apple MPS, CPU
(`src/utils/device.py`); every tensor is float32.

## Layout

```text
configs/            phase configs (seed, data contract, frozen filters and split)
data/raw/           CAS CSV files (not committed; SHA256SUMS.txt is)
data/processed/     <vintage>/observed/*.npz (upper triangle + features)
                    <vintage>/targets/*.npz  (lower-triangle truth), companies.csv
data/splits/        frozen GRCODE -> validation / test assignment
src/data/           loader, triangle isolation, features, filters, split, reports
src/utils/          device, seeding, run records
tests/              pytest suite (canary leakage tests in test_no_leakage.py)
reports/            generated summaries, exclusion list, audit samples
runs/               per-run config, git hash, environment, log, output hashes (not committed)
```

## Data

CAS Loss Reserving Database, "Loss Reserving Data Pulled from NAIC Schedule P":
<https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p>.
Accident years 1988-1997 compiled by Meyers and Shi (updated 2011-09-01); accident years
1998-2007 compiled for the CAS by S&P Global Market Intelligence (updated 2025-12).
Publications using these files should acknowledge that they were accessed from that CAS page.
