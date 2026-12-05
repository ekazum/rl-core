"""``OptionTransitions`` — the moves options made during calls, kept for their learners.

``OptionRunner`` fills it when asked to record. A state is kept as the
environment's ``snapshot`` gives it, so the project decides its stored form.
Each move belongs to one option and is one of two kinds:

* a primitive step: the state, the action, its reward and ticks, the next state,
  the option's mask there, and whether the episode ended with it;
* a hand-back: the state where the option stopped, its stop action, and the
  calling agent's mask at that same state. Its target is the caller's value of
  that state, with no reward and no discount: the stop takes no time.

A call that ended because no primitive action was valid on its first step
records nothing. ``take`` hands one option's moves over and forgets them.
"""

from typing import Any

import numpy as np


class OptionTransitions:
    """The recorded moves of every option, per option, in the order they happened."""

    def __init__(self, num_options: int) -> None:
        """Start empty for every option in ``[0, num_options)``."""
        if num_options < 1:
            raise ValueError(f"num_options must be >= 1; got {num_options}")
        self._num_options = int(num_options)
        self._moves: list[list[dict[str, Any]]] = [[] for _ in range(self._num_options)]
        self._counts = [0] * self._num_options

    @property
    def num_options(self) -> int:
        """How many options are recorded."""
        return self._num_options

    def add_steps(self, option: int, snapshots: Any, actions: np.ndarray,
                  rewards: np.ndarray, ticks: np.ndarray, next_snapshots: Any,
                  next_invalid: np.ndarray, ended: np.ndarray) -> None:
        """Record one primitive step of ``option`` per row; ``N`` rows in each argument."""
        n = self._rows(option, actions, rewards, ticks, next_invalid, ended)
        if n == 0:
            return
        self._add(option, n, {
            "snapshots": snapshots,
            "actions": np.asarray(actions, dtype=np.int64),
            "rewards": np.asarray(rewards, dtype=np.float32),
            "ticks": np.asarray(ticks, dtype=np.float32),
            "next_snapshots": next_snapshots,
            "next_invalid": np.asarray(next_invalid, dtype=bool),
            "ended": np.asarray(ended, dtype=bool),
            "hand_back": np.zeros(n, dtype=bool),
            "parent_invalid": None,
        })

    def add_hand_backs(self, option: int, snapshots: Any, actions: np.ndarray,
                       parent_invalid: np.ndarray) -> None:
        """Record one stop of ``option`` per row, with the caller's mask at that state."""
        n = self._rows(option, actions, parent_invalid)
        if n == 0:
            return
        self._add(option, n, {
            "snapshots": snapshots,
            "actions": np.asarray(actions, dtype=np.int64),
            "rewards": np.zeros(n, dtype=np.float32),
            "ticks": np.zeros(n, dtype=np.float32),
            "next_snapshots": snapshots,
            "next_invalid": None,
            "ended": np.zeros(n, dtype=bool),
            "hand_back": np.ones(n, dtype=bool),
            "parent_invalid": np.asarray(parent_invalid, dtype=bool),
        })

    def count(self, option: int) -> int:
        """How many moves of ``option`` are recorded."""
        self._check(option)
        return self._counts[option]

    def take(self, option: int) -> list[dict[str, Any]]:
        """``option``'s moves, one dict per recorded batch, in order; and forget them.

        Keys: ``snapshots``, ``actions``, ``rewards``, ``ticks``,
        ``next_snapshots``, ``next_invalid`` (None on a hand-back), ``ended``,
        ``hand_back`` (bool, True for a stop) and ``parent_invalid`` (the
        caller's mask; None on a primitive step). A hand-back's
        ``next_snapshots`` is its ``snapshots``.
        """
        self._check(option)
        moves, self._moves[option] = self._moves[option], []
        self._counts[option] = 0
        return moves

    def _add(self, option: int, n: int, move: dict[str, Any]) -> None:
        """Append one batch of ``n`` moves of ``option``."""
        self._moves[option].append(move)
        self._counts[option] += n

    def _rows(self, option: int, *columns: np.ndarray) -> int:
        """The shared row count of ``columns``; raises ``ValueError`` when they differ."""
        self._check(option)
        lengths = {int(np.shape(c)[0]) for c in columns}
        if len(lengths) != 1:
            raise ValueError(f"the columns disagree on the number of rows: {sorted(lengths)}")
        return lengths.pop()

    def _check(self, option: int) -> None:
        """Raise ``ValueError`` for an option outside ``[0, num_options)``."""
        if not 0 <= option < self._num_options:
            raise ValueError(f"option must be in [0, {self._num_options}); got {option}")
