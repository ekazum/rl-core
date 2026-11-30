"""A small environment for the option tests: four tests, two options, one limit.

Actions 0..3 take a test and 4 is stop. Option 0 owns tests 0 and 1, option 1
owns 2 and 3. Test ``a`` pays ``a + 1``. A row ends at ``limit`` tests.
"""

import numpy as np

STOP = 4
OWNED = ((0, 1), (2, 3))


class TestsEnvironment:
    """Meets ``OptionEnvironmentProtocol``; the state is the ``(N, 4)`` taken mask."""

    __test__ = False   # not a pytest class

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._batches: list[int] = []

    @property
    def batches(self) -> list[int]:
        """The number of rows of every step, in order."""
        return self._batches

    def stop_index(self, option: int) -> int:
        return STOP

    def observe(self, state: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return state[rows].astype(np.float32)

    def invalid(self, state: np.ndarray, rows: np.ndarray, option: int) -> np.ndarray:
        out = np.ones((rows.size, 5), dtype=bool)
        for test in OWNED[option]:
            out[:, test] = state[rows, test]
        out[:, STOP] = False
        return out

    def step(self, state: np.ndarray, rows: np.ndarray,
             actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert not state[rows, actions].any()
        state[rows, actions] = True
        self._batches.append(rows.size)
        return (actions + 1.0, np.ones(rows.size),
                state[rows].sum(axis=1) >= self._limit)
