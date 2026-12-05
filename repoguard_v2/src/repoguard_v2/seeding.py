"""One place to seed every random number generator the project uses."""

from __future__ import annotations

import hashlib
import random

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # torch is only needed for the RL controllers
        pass


def stable_unit(*parts: object) -> float:
    """Deterministic pseudo-random number in [0, 1) derived from ``parts``.

    Python's ``hash()`` is salted per process, so it cannot be used for reproducible decisions.
    """
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64
