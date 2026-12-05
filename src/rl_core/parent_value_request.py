"""``ParentValueRequest`` — states an option stopped in, awaiting the calling agent's values.

An option's target worker sends it to the caller's ``QTargetWorker`` queue, so
the caller's target network is read only by the thread that owns it, never in
the middle of a sync. The caller's worker answers ``(B, A_parent)`` values; the
requester applies the caller's mask, takes the best valid value, caps it and
uses it undiscounted.
"""

from concurrent.futures import Future
from dataclasses import dataclass

import torch


@dataclass
class ParentValueRequest:
    """``inputs`` ``(B, D)``, the caller's network input → ``(B, A_parent)`` on ``response``."""

    inputs: torch.Tensor
    response: Future
