"""Work arounds for PyTorch on ROCm 7.2.1 for Windows (RX 7900 XTX).

1. Batch norm: MIOpen's batch-norm kernel fails to compile; see below.
2. Ordering: without a device sync between loss.backward() and optimizer.step(), the
   loss is NaN by step 2 (measured; with the sync, 40 steps run clean on the same
   batches). NEEDS_SYNC tells the training loop to sync there.

With ROCm 7.2.1 on Windows, MIOpen's BatchNormFwdTrainSpatial kernel fails to build
("Code object build failed"). Convolutions through MIOpen work, so only batch norm is
routed to PyTorch's native kernel by turning MIOpen off around that one call.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_original = F.batch_norm
NEEDS_SYNC = bool(getattr(torch.version, "hip", None))


def _batch_norm_native(*args, **kwargs):
    with torch.backends.cudnn.flags(enabled=False):
        return _original(*args, **kwargs)


def apply() -> None:
    if getattr(torch.version, "hip", None) and F.batch_norm is not _batch_norm_native:
        F.batch_norm = _batch_norm_native
