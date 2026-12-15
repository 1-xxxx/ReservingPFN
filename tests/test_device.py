"""Device selection (cuda -> mps -> cpu), float32 policy and seeding."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.utils import device as dev
from src.utils.seed import set_global_seed


@pytest.mark.parametrize(
    "cuda, mps, expected",
    [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_device_order(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(dev, "mps_available", lambda: mps)
    assert dev.select_device("auto").type == expected


def test_explicit_unavailable_device_raises(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(dev, "mps_available", lambda: False)
    with pytest.raises(RuntimeError):
        dev.select_device("cuda")
    with pytest.raises(RuntimeError):
        dev.select_device("mps")
    assert dev.select_device("cpu").type == "cpu"
    with pytest.raises(ValueError):
        dev.select_device("tpu")


def test_real_auto_device_is_usable():
    d = dev.select_device("auto")
    x = dev.to_device(np.ones((4, 3), dtype=np.float64), d)
    assert x.dtype == torch.float32 and x.device.type == d.type
    assert float((x @ x.T).sum().cpu()) == 48.0  # 4x4 matrix of 3s


def test_float32_default():
    previous = torch.get_default_dtype()
    try:
        dev.configure_torch_defaults()
        assert torch.get_default_dtype() == torch.float32
        assert torch.zeros(2).dtype == torch.float32
    finally:
        torch.set_default_dtype(previous)


def test_global_seed_reproducible():
    set_global_seed(123)
    a = (np.random.rand(3), torch.rand(3), np.random.default_rng(123).random(3))
    set_global_seed(123)
    b = (np.random.rand(3), torch.rand(3), np.random.default_rng(123).random(3))
    np.testing.assert_array_equal(a[0], b[0])
    assert torch.equal(a[1], b[1])
    np.testing.assert_array_equal(a[2], b[2])
