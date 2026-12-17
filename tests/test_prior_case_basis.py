"""Paper revision ablation (docs/paper_revision_plan.md): case reserves on the expected instead of the realized basis.

The expected basis must change the case reserves only: paid, premiums, targets and every other random draw stay
bitwise identical, so the paired 5M runs see the same synthetic triangles apart from their case reserves.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch
import yaml

from src.prior_engine.generator import PriorConfig, generate

ROOT = Path(__file__).resolve().parents[1]
CFG = PriorConfig.from_dict(yaml.safe_load((ROOT / "configs/phase2_prior.yaml").read_text(encoding="utf-8"))["prior"])
EXP = dataclasses.replace(CFG, case_basis="expected")
PAID_COLS = (3, 4)  # paid_inc_lr, paid_cum_lr (token columns 0-2 are positions)


def _gen(cfg: PriorConfig, seed: int = 11, b: int = 2048):
    return generate(cfg, b, torch.Generator().manual_seed(seed))


def test_frozen_prior_is_the_realized_basis():
    assert CFG.case_basis == "realized"
    a = _gen(CFG)
    b = _gen(dataclasses.replace(CFG, case_basis="realized"))
    assert torch.equal(a.paid_cum, b.paid_cum) and torch.equal(a.incurred_cum, b.incurred_cum)


def test_expected_basis_changes_case_reserves_only():
    a, e = _gen(CFG), _gen(EXP)
    for name in ("paid_cum", "ep", "target_r", "target_r_total", "family", "noise"):
        assert torch.equal(getattr(a, name), getattr(e, name)), name
    for k in a.flags:
        assert torch.equal(a.flags[k], e.flags[k])
    for c in (0, 1, 2) + PAID_COLS:
        assert torch.equal(a.tokens[..., c], e.tokens[..., c])
    assert not torch.equal(a.incurred_cum, e.incurred_cum)
    assert torch.isfinite(e.incurred_cum).all() and torch.isfinite(e.tokens).all()
    case = e.incurred_cum - e.paid_cum
    clean = ~(e.flags["artefact"] | e.flags["recovery"])  # recoveries and artefacts can move paid below incurred
    assert (case[clean] >= -1e-5).all()
    # triangles without case reserves keep none on either basis
    none = e.flags["no_case"] & ~e.flags["heavy"] & ~e.flags["artefact"]
    assert torch.equal((a.incurred_cum - a.paid_cum)[none], case[none])


def test_expected_basis_carries_less_information_about_future_payments():
    """On the realized basis the latest case reserve is built from the future payments themselves, so it tracks the
    realized reserve more closely than the expected basis does (rank correlation over many draws)."""
    a, e = _gen(CFG, seed=5, b=20000), _gen(EXP, seed=5, b=20000)
    keep = ~(a.flags["heavy"] | a.flags["no_case"] | a.flags["artefact"])
    latest = torch.arange(10, 0, -1) - 1  # 0-based latest lag of AY i

    def os_latest(batch):
        case = batch.incurred_cum - batch.paid_cum
        return case[:, torch.arange(10), latest][:, 1:].sum(dim=1)

    def ranks(x):
        return x.argsort().argsort().to(torch.float64)

    def spearman(x, y):
        rx, ry = ranks(x), ranks(y)
        rx, ry = rx - rx.mean(), ry - ry.mean()
        return float((rx * ry).sum() / torch.sqrt((rx**2).sum() * (ry**2).sum()))

    y = a.target_r[:, 1:].sum(dim=1)[keep]
    assert spearman(os_latest(a)[keep], y) > spearman(os_latest(e)[keep], y)


def test_config_rejects_unknown_case_basis():
    d = yaml.safe_load((ROOT / "configs/phase2_prior.yaml").read_text(encoding="utf-8"))["prior"]
    assert PriorConfig.from_dict({**d, "case_basis": "expected"}).case_basis == "expected"
    with pytest.raises(ValueError):
        PriorConfig.from_dict({**d, "case_basis": "oracle"})
