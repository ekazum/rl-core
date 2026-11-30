"""``OptionEnvironmentProtocol`` — the batched environment ``OptionRunner`` runs options in.

The state belongs to the project: the runner passes it through and never reads
it. ``rows`` are the row numbers of that state the call is about, ascending.
"""

from typing import Protocol

import numpy as np


class OptionEnvironmentProtocol[StateT](Protocol):
    """Observations, action masks and primitive steps of a batch of rows."""

    def stop_index(self, option: int) -> int:
        """The action of ``option`` that hands control back."""

    def observe(self, state: StateT, rows: np.ndarray) -> np.ndarray:
        """``(len(rows), D)`` float32 — the input of the options' policies."""

    def invalid(self, state: StateT, rows: np.ndarray, option: int) -> np.ndarray:
        """``(len(rows), A)`` bool — True where ``option`` may not take the action."""

    def step(self, state: StateT, rows: np.ndarray,
             actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply one primitive action per row, in place.

        Returns ``(rewards, ticks, ended)``, each ``(len(rows),)``: the reward,
        the time the action took, and whether the episode ended with it. A row
        must run out of valid primitive actions or end after finitely many steps.
        """
