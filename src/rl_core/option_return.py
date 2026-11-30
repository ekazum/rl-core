"""``OptionReturn`` — what one option call per row earned, and how long it took.

A step of duration τ that starts ``t`` ticks into the call adds
``γ^(t + τ - 1) · r``, so a call of one step earns what ``DQNLearner``'s SMDP
target gives that step. The value after the call is discounted by ``γ^ticks``:
the learner's ``rewards_discounted`` target.
"""

import numpy as np


class OptionReturn:
    """Per row: the discounted and the plain reward, ticks, steps, and whether the episode ended."""

    def __init__(self, n_rows: int, gamma: float) -> None:
        """Start ``n_rows`` calls with nothing earned."""
        if not 0.0 < gamma <= 1.0:
            raise ValueError(f"gamma must be in (0, 1]; got {gamma}")
        self._gamma = float(gamma)
        self._discounted = np.zeros(n_rows, dtype=np.float64)
        self._total = np.zeros(n_rows, dtype=np.float64)
        self._ticks = np.zeros(n_rows, dtype=np.float64)
        self._steps = np.zeros(n_rows, dtype=np.int64)
        self._ended = np.zeros(n_rows, dtype=bool)

    @property
    def discounted(self) -> np.ndarray:
        """``(N,)`` float32 — the reward of the call, discounted to its start."""
        return self._discounted.astype(np.float32)

    @property
    def total(self) -> np.ndarray:
        """``(N,)`` float32 — the plain sum of the step rewards, for logs."""
        return self._total.astype(np.float32)

    @property
    def ticks(self) -> np.ndarray:
        """``(N,)`` float32 — the duration of the call."""
        return self._ticks.astype(np.float32)

    @property
    def steps(self) -> np.ndarray:
        """``(N,)`` int64 — the primitive actions taken."""
        return self._steps.copy()

    @property
    def ended(self) -> np.ndarray:
        """``(N,)`` bool — the episode ended inside the call."""
        return self._ended.copy()

    def add(self, positions: np.ndarray, rewards: np.ndarray, ticks: np.ndarray,
            ended: np.ndarray) -> None:
        """Add one step of the calls at ``positions``, each at most once."""
        exponent = self._ticks[positions] + ticks - 1.0
        self._discounted[positions] += self._gamma ** exponent * rewards
        self._total[positions] += rewards
        self._ticks[positions] += ticks
        self._steps[positions] += 1
        self._ended[positions] |= ended
