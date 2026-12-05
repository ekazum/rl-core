"""``PolicyProtocol`` — what ``OptionRunner`` asks of an option's policy.

``FrozenPolicy`` (a stored snapshot) and ``LivePolicy`` (a copy of a network
still learning) both meet it.
"""

from typing import Protocol

import numpy as np


class PolicyProtocol(Protocol):
    """Masked-greedy actions for a batch of observations."""

    def act(self, observations: np.ndarray, invalid: np.ndarray) -> np.ndarray:
        """``(N,)`` int64 — the valid action of the highest value per row.

        ``observations`` is ``(N, D)`` float32 and ``invalid`` ``(N, A)`` bool,
        True where masked. Raises ``ValueError`` for a row without a valid action.
        """
