"""``OptionRunner`` — run one frozen option per row until each hands control back.

An option is a policy over primitive actions plus a stop action. Every row of a
call runs its own option; the rows step together, with one forward per option
and one environment step per tick. A row's call ends when

- its policy chooses stop, which is masked on the first step, or
- no primitive action is valid for it, also on the first step, or
- the episode ends with one of its actions.

Nothing is kept between calls, so several threads may share one runner.
"""

from collections.abc import Sequence

import numpy as np

from rl_core.frozen_policy import FrozenPolicy
from rl_core.option_return import OptionReturn
from rl_core.protocols.option_environment_protocol import OptionEnvironmentProtocol


class OptionRunner[StateT]:
    """Runs frozen options to their stop in a batched environment."""

    def __init__(self, env: OptionEnvironmentProtocol[StateT],
                 policies: Sequence[FrozenPolicy], gamma: float) -> None:
        """``policies[o]`` is the policy of option ``o``; ``gamma`` discounts per tick."""
        self._env = env
        self._policies = list(policies)
        self._gamma = float(gamma)

    def run(self, state: StateT, rows: np.ndarray, options: np.ndarray) -> OptionReturn:
        """Run ``options[k]`` on row ``rows[k]``, in place; what each call earned.

        ``rows`` are ascending and distinct; results are in their order.
        """
        if rows.shape != options.shape:
            raise ValueError(f"{rows.size} rows but {options.size} options")
        if rows.size and not (0 <= options.min() and options.max() < len(self._policies)):
            raise ValueError(f"options must be in [0, {len(self._policies)})")
        if np.any(np.diff(rows) <= 0):
            raise ValueError("rows must be ascending and distinct")
        earned = OptionReturn(rows.size, self._gamma)
        active = np.arange(rows.size)
        first = True
        while active.size:
            positions, actions = self._choose(state, rows, options, active, first)
            if positions.size == 0:
                break
            rewards, ticks, ended = self._env.step(state, rows[positions], actions)
            earned.add(positions, rewards, ticks, ended)
            active = positions[~ended]
            first = False
        return earned

    def _choose(self, state: StateT, rows: np.ndarray, options: np.ndarray,
                active: np.ndarray, first: bool) -> tuple[np.ndarray, np.ndarray]:
        """The calls that go on, and the primitive action of each."""
        chosen = np.full(rows.size, -1, dtype=np.int64)               # -1 = handed back
        for option in np.unique(options[active]).tolist():
            positions = active[options[active] == option]
            stop = self._env.stop_index(option)
            invalid = self._env.invalid(state, rows[positions], option)
            primitives = invalid.copy()
            primitives[:, stop] = True
            movable = ~primitives.all(axis=1)
            positions = positions[movable]
            if positions.size == 0:
                continue
            # The first step takes a primitive action.
            mask = (primitives if first else invalid)[movable]
            actions = self._policies[option].act(
                self._env.observe(state, rows[positions]), mask)
            going = actions != stop
            chosen[positions[going]] = actions[going]
        going_on = np.flatnonzero(chosen >= 0)
        return going_on, chosen[going_on]
