"""Global seeding for Python, NumPy and PyTorch (AGENTS.md §1.2 rule 5)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_global_seed(seed: int, deterministic: bool = True) -> np.random.Generator:
    """Seed every RNG the project uses and return a NumPy Generator for local use.

    PYTHONHASHSEED only affects interpreters started after it is set, so it is
    exported here for subprocesses (e.g. multiprocessing workers).
    """
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative int")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    return np.random.default_rng(seed)
