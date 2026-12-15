"""Download the CAS Loss Reserving Database (NAIC Schedule P, six lines, two vintages).

Usage:  uv run python scripts/download_schedule_p.py [--verify-only]

Files are saved under data/raw/<vintage>/ and checked against data/raw/SHA256SUMS.txt.
data/raw is read-only input: nothing in the pipeline writes to it.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SUMS = RAW / "SHA256SUMS.txt"
PAGE = "https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p"

SOURCES = {
    "cas_1988_1997": {
        f"{line}_pos.csv": f"https://www.casact.org/sites/default/files/2021-04/{line}_pos.csv"
        for line in ("ppauto", "comauto", "wkcomp", "medmal", "othliab", "prodliab")
    },
    "cas_1998_2007": {
        "ppauto_pos_98-07.csv": "https://www.casact.org/sites/default/files/2026-03/ppauto_pos98-07%20%281%29.csv",
        **{
            f"{line}_pos_98-07.csv": f"https://www.casact.org/sites/default/files/2026-03/{line}_pos_98-07.csv"
            for line in ("comauto", "wkcomp", "medmal", "othliab", "prodliab")
        },
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_sums() -> dict[str, str]:
    if not SUMS.exists():
        return {}
    out = {}
    for line in SUMS.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            digest, name = line.split(maxsplit=1)
            out[name.strip()] = digest
    return out


def verify(expected: dict[str, str]) -> list[str]:
    problems = []
    for vintage, files in SOURCES.items():
        for name in files:
            rel = f"{vintage}/{name}"
            path = RAW / vintage / name
            if not path.exists():
                problems.append(f"missing {rel}")
            elif rel in expected and sha256(path) != expected[rel]:
                problems.append(f"checksum mismatch {rel}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--write-sums", action="store_true", help="record checksums of the files on disk")
    args = ap.parse_args()
    expected = read_sums()
    if not args.verify_only:
        for vintage, files in SOURCES.items():
            (RAW / vintage).mkdir(parents=True, exist_ok=True)
            for name, url in files.items():
                dest = RAW / vintage / name
                if dest.exists():
                    continue
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research data download)"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    dest.write_bytes(resp.read())
                print(f"downloaded {vintage}/{name}")
    if args.write_sums:
        lines = [f"# SHA-256 of the CAS files as downloaded from {PAGE}"]
        for vintage, files in SOURCES.items():
            for name in files:
                lines.append(f"{sha256(RAW / vintage / name)}  {vintage}/{name}")
        SUMS.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {SUMS}")
        return 0
    problems = verify(expected)
    for p in problems:
        print(p, file=sys.stderr)
    print("all files present and verified" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
