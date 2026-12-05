"""``LivePolicy`` — masked-greedy actions of a copy of a network that is still learning.

The learner owns the network; the actors act on this copy. ``refresh`` loads
new weights into it, under a lock, so an actor never acts on a half-loaded
copy. Exploration is the caller's (``OptionRunner``): the policy itself is
greedy, like ``FrozenPolicy``.
"""

import threading

import numpy as np
import torch
from torch import nn

from rl_core.frozen_policy import FrozenPolicy


class LivePolicy(FrozenPolicy):
    """A refreshable copy of a learning network, acting greedily on valid actions."""

    def __init__(self, network: nn.Module, device: torch.device) -> None:
        """Take ``network`` as the copy (not the learner's own module), on ``device``.

        The copy is put in eval mode without gradients; the learner's network is
        never touched.
        """
        super().__init__(network, device)
        self._lock = threading.Lock()
        self._refreshes = 0

    @property
    def refreshes(self) -> int:
        """How many times ``refresh`` has loaded new weights."""
        return self._refreshes

    def refresh(self, state_dict: dict) -> None:
        """Load the learner's current weights into the copy."""
        with self._lock:
            self._network.load_state_dict(state_dict)
            self._refreshes += 1

    def act(self, observations: np.ndarray, invalid: np.ndarray) -> np.ndarray:
        """``(N,)`` int64 — the valid action of the highest value per row.

        ``invalid`` ``(N, A)`` is True where masked. Raises ``ValueError`` for a
        row without a valid action.
        """
        with self._lock:
            return super().act(observations, invalid)
