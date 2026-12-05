"""``LearningOptionEnvironmentProtocol`` — an option environment whose options are trained.

When ``OptionRunner`` records the options' moves for their learners it needs two
things the plain protocol lacks: what the project stores of a state (its replay
row may differ from the policy's input), and the calling agent's mask at a
hand-back, which values the option's stop.
"""

from typing import Any, Protocol, runtime_checkable

import numpy as np

from rl_core.protocols.option_environment_protocol import OptionEnvironmentProtocol


@runtime_checkable
class LearningOptionEnvironmentProtocol[StateT](OptionEnvironmentProtocol[StateT], Protocol):
    """``OptionEnvironmentProtocol`` plus a state's stored form and the caller's mask."""

    def snapshot(self, state: StateT, rows: np.ndarray) -> Any:
        """What the project stores of ``rows``' current state, ``len(rows)`` entries.

        Taken before and after each step; the runner keeps it as given.
        """

    def parent_invalid(self, state: StateT, rows: np.ndarray, option: int) -> np.ndarray:
        """``(len(rows), A_parent)`` bool — the caller's mask once ``option`` hands back.

        True where the calling agent may not take the action at that state.
        """
