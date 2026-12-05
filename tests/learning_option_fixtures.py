"""The option tests' environment, made learnable: snapshots and the caller's mask.

The caller has seven actions: the four tests, stop (4) and one call per option
(5, 6). After a hand-back it may take any test not yet taken and stop, but no
call.
"""

import numpy as np

from option_fixtures import TestsEnvironment

PARENT_ACTIONS = 7


class LearningTestsEnvironment(TestsEnvironment):
    """Meets ``LearningOptionEnvironmentProtocol``; a snapshot is a copy of the taken mask."""

    __test__ = False   # not a pytest class

    @staticmethod
    def snapshot(state: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return state[rows].copy()

    @staticmethod
    def parent_invalid(state: np.ndarray, rows: np.ndarray, option: int) -> np.ndarray:
        out = np.ones((rows.size, PARENT_ACTIONS), dtype=bool)
        out[:, :4] = state[rows]
        out[:, 4] = False
        return out
