"""Walk-forward validation (protocol §7): expanding train, fixed test blocks,
embargo x between train end and test start (targets reach x bars ahead)."""
from __future__ import annotations

import numpy as np


def walk_forward(n: int, first_train: int, test_block: int, embargo: int):
    """Yield (train_idx, test_idx); the last partial test block is used too."""
    pos = first_train
    while pos < n:
        test = np.arange(pos, min(pos + test_block, n))
        train = np.arange(0, pos - embargo)
        if len(test) and len(train) > 1000:
            yield train, test
        pos += test_block
