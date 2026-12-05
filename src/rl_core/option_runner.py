"""``OptionRunner`` — run one option per row until each hands control back.

An option is a policy over primitive actions plus a stop action. Every row of a
call runs its own option; the rows step together, with one forward per option
and one environment step per tick. A row's call ends when

- its policy chooses stop, which is masked on the first step, or
- no primitive action is valid for it, also on the first step, or
- the episode ends with one of its actions.

The policies are frozen (``FrozenPolicy``) or still learning (``LivePolicy``).
For options that learn, a call can explore (a random valid action per row with
probability ``epsilon``) and record every move in an ``OptionTransitions``.
Both are off by default. A stop is recorded whether the policy chose it or no
primitive action was left after the first step.

Nothing is kept between calls, so several threads may share one runner.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

from rl_core.option_return import OptionReturn
from rl_core.option_transitions import OptionTransitions
from rl_core.protocols.learning_option_environment_protocol import (
    LearningOptionEnvironmentProtocol)
from rl_core.protocols.option_environment_protocol import OptionEnvironmentProtocol
from rl_core.protocols.policy_protocol import PolicyProtocol

type Explore = tuple[np.ndarray, np.random.Generator]
type Recorder[S] = tuple[OptionTransitions, LearningOptionEnvironmentProtocol[S]]


class OptionRunner[StateT]:
    """Runs options to their stop in a batched environment."""

    def __init__(self, env: OptionEnvironmentProtocol[StateT],
                 policies: Sequence[PolicyProtocol], gamma: float,
                 explore_weights: Sequence[np.ndarray | None] | None = None) -> None:
        """``policies[o]`` is the policy of option ``o``; ``gamma`` discounts per tick.

        ``explore_weights[o]``, when given, weighs ``o``'s random actions
        ``(A,)``, non-negative; None draws uniformly among the valid ones. A row
        whose valid actions all weigh 0 draws uniformly too.
        """
        self._env = env
        self._policies: list[PolicyProtocol] = list(policies)
        self._gamma = float(gamma)
        weights = (list(explore_weights) if explore_weights is not None
                   else [None] * len(self._policies))
        if len(weights) != len(self._policies):
            raise ValueError(f"{len(weights)} explore weights for {len(self._policies)} options")
        for w in weights:
            if w is not None and (np.ndim(w) != 1 or np.any(np.asarray(w) < 0)):
                raise ValueError("explore weights must be 1-D and non-negative")
        self._explore_weights: list[np.ndarray | None] = [
            None if w is None else np.asarray(w, dtype=np.float64) for w in weights]

    def run(self, state: StateT, rows: np.ndarray, options: np.ndarray,
            epsilon: np.ndarray | None = None, rng: np.random.Generator | None = None,
            record: OptionTransitions | None = None) -> OptionReturn:
        """Run ``options[k]`` on row ``rows[k]``, in place; what each call earned.

        ``rows`` are ascending and distinct; results are in their order.
        ``epsilon`` ``(len(rows),)`` is each row's exploration rate and needs
        ``rng``; ``record`` receives every move and needs an environment that
        meets ``LearningOptionEnvironmentProtocol``.
        """
        self._check_call(rows, options, epsilon, rng, record)
        explore: Explore | None = (epsilon, rng) if epsilon is not None and rng is not None else None
        recorder: Recorder[StateT] | None = (
            (record, self._learning_env()) if record is not None else None)
        earned = OptionReturn(rows.size, self._gamma)
        active = np.arange(rows.size)
        first = True
        while active.size:
            positions, actions, before = self._choose(
                state, rows, options, active, first, explore, recorder)
            if positions.size == 0:
                break
            rewards, ticks, ended = self._env.step(state, rows[positions], actions)
            earned.add(positions, rewards, ticks, ended)
            if recorder is not None:
                self._record_steps(state, rows, options, positions, actions,
                                   (rewards, ticks, ended), before, recorder)
            active = positions[~ended]
            first = False
        return earned

    def _check_call(self, rows: np.ndarray, options: np.ndarray, epsilon: np.ndarray | None,
                    rng: np.random.Generator | None,
                    record: OptionTransitions | None) -> None:
        """Raise ``ValueError`` for a call ``run`` cannot make."""
        if rows.shape != options.shape:
            raise ValueError(f"{rows.size} rows but {options.size} options")
        if rows.size and not (0 <= options.min() and options.max() < len(self._policies)):
            raise ValueError(f"options must be in [0, {len(self._policies)})")
        if np.any(np.diff(rows) <= 0):
            raise ValueError("rows must be ascending and distinct")
        if epsilon is not None:
            if rng is None:
                raise ValueError("epsilon needs rng")
            if epsilon.shape != rows.shape:
                raise ValueError(f"{rows.size} rows but {epsilon.size} epsilons")
            if np.any((epsilon < 0.0) | (epsilon > 1.0)):
                raise ValueError("epsilon must be in [0, 1]")
        if record is not None and record.num_options != len(self._policies):
            raise ValueError(
                f"record has {record.num_options} options, the runner {len(self._policies)}")

    def _choose(self, state: StateT, rows: np.ndarray, options: np.ndarray,
                active: np.ndarray, first: bool, explore: Explore | None,
                recorder: Recorder[StateT] | None,
                ) -> tuple[np.ndarray, np.ndarray, dict[int, Any]]:
        """The calls that go on, the primitive action of each, and their states per option.

        The states (``snapshot`` before the step) are kept only when recording;
        the stops are recorded here.
        """
        chosen = np.full(rows.size, -1, dtype=np.int64)               # -1 = handed back
        before: dict[int, Any] = {}
        for option in np.unique(options[active]).tolist():
            positions = active[options[active] == option]
            stop = self._env.stop_index(option)
            invalid = self._env.invalid(state, rows[positions], option)
            primitives = invalid.copy()
            primitives[:, stop] = True
            movable = ~primitives.all(axis=1)
            if recorder is not None and not first:
                # No primitive action is left: the option stops.
                self._hand_back(state, rows, option, positions[~movable & ~invalid[:, stop]],
                                stop, recorder)
            positions = positions[movable]
            if positions.size == 0:
                continue
            # The first step takes a primitive action.
            mask = (primitives if first else invalid)[movable]
            actions = self._policies[int(option)].act(
                self._env.observe(state, rows[positions]), mask)
            if explore is not None:
                actions = self._explore(int(option), mask, actions, explore[0][positions],
                                        explore[1])
            going = actions != stop
            if recorder is not None:
                self._hand_back(state, rows, option, positions[~going], stop, recorder)
                if going.any():
                    before[option] = recorder[1].snapshot(state, rows[positions[going]])
            chosen[positions[going]] = actions[going]
        going_on = np.flatnonzero(chosen >= 0)
        return going_on, chosen[going_on], before

    def _explore(self, option: int, invalid: np.ndarray, greedy: np.ndarray,
                 epsilon: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """``(N,)`` — ``greedy``, with a random valid action on the rows that explore."""
        explores = rng.random(greedy.size) < epsilon
        if not explores.any():
            return greedy
        valid = ~invalid[explores]
        weights = valid.astype(np.float64)
        prior = self._explore_weights[option]
        if prior is not None:
            weights *= prior[None, :]
        unweighted = weights.sum(axis=1) <= 0.0
        weights[unweighted] = valid[unweighted]
        cumulative = np.cumsum(weights, axis=1)
        draws = rng.random(weights.shape[0]) * cumulative[:, -1]
        out = greedy.copy()
        out[explores] = (cumulative > draws[:, None]).argmax(axis=1)
        return out

    @staticmethod
    def _hand_back(state: StateT, rows: np.ndarray, option: int, positions: np.ndarray,
                   stop: int, recorder: Recorder[StateT]) -> None:
        """Record the stops of ``option`` at ``positions``, with the caller's mask."""
        if positions.size == 0:
            return
        record, env = recorder
        picked = rows[positions]
        record.add_hand_backs(option, env.snapshot(state, picked),
                              np.full(positions.size, stop, dtype=np.int64),
                              env.parent_invalid(state, picked, option))

    @staticmethod
    def _record_steps(state: StateT, rows: np.ndarray, options: np.ndarray,
                      positions: np.ndarray, actions: np.ndarray,
                      outcome: tuple[np.ndarray, np.ndarray, np.ndarray],
                      before: dict[int, Any], recorder: Recorder[StateT]) -> None:
        """Record the tick's primitive steps per option; an ended row's next mask is all False."""
        record, env = recorder
        rewards, ticks, ended = outcome
        for option, snapshots in before.items():
            mine = options[positions] == option
            picked = rows[positions[mine]]
            next_invalid = np.array(env.invalid(state, picked, option), dtype=bool)
            next_invalid[ended[mine]] = False
            record.add_steps(option, snapshots, actions[mine], rewards[mine], ticks[mine],
                             env.snapshot(state, picked), next_invalid, ended[mine])

    def _learning_env(self) -> LearningOptionEnvironmentProtocol[StateT]:
        """The environment as one that gives the caller's mask; raises ``TypeError`` otherwise."""
        env = self._env
        if not isinstance(env, LearningOptionEnvironmentProtocol):
            raise TypeError("recording needs an environment with snapshot and parent_invalid")
        return env
