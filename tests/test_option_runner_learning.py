"""Tests of ``OptionRunner`` exploring and recording for options that learn."""

import numpy as np
import pytest
import torch
from torch import nn

from learning_option_fixtures import LearningTestsEnvironment
from option_fixtures import STOP, TestsEnvironment
from rl_core import LivePolicy, OptionRunner, OptionTransitions

GAMMA = 0.9


def policy(values: list[float]) -> LivePolicy:
    """A policy whose action values are ``values`` in every state."""
    network = nn.Linear(4, 5)
    with torch.no_grad():
        network.weight.zero_()
        network.bias.copy_(torch.tensor(values))
    return LivePolicy(network, torch.device("cpu"))


def runner(env: TestsEnvironment, stop_value: float,
           explore_weights: list[np.ndarray | None] | None = None,
           ) -> OptionRunner[np.ndarray]:
    """Both options prefer lower test numbers; ``stop_value`` places stop among them."""
    values = [4.0, 3.0, 2.0, 1.0, stop_value]
    return OptionRunner(env, [policy(values), policy(values)], GAMMA, explore_weights)


def recorded(stop_value: float, start: list[bool], option: int,
             limit: int = 9) -> tuple[list[dict], np.ndarray]:
    """One recorded call on one row; the option's moves and the row's state after."""
    state = np.array([start])
    record = OptionTransitions(2)
    runner(LearningTestsEnvironment(limit), stop_value).run(
        state, np.array([0]), np.array([option]), record=record)
    return record.take(option), state


def test_steps_are_recorded_and_running_out_is_a_stop() -> None:
    moves, _ = recorded(-1.0, [False] * 4, option=1)
    assert [m["hand_back"].tolist() for m in moves] == [[False], [False], [True]]
    first, second, stop = moves
    assert first["snapshots"].tolist() == [[False] * 4]
    assert first["actions"].tolist() == [2]
    assert first["rewards"].tolist() == [3.0]
    assert first["next_snapshots"].tolist() == [[False, False, True, False]]
    assert first["next_invalid"].tolist() == [[True, True, True, False, False]]
    assert second["actions"].tolist() == [3]
    assert stop["actions"].tolist() == [STOP]
    assert stop["snapshots"].tolist() == [[False, False, True, True]]
    assert stop["parent_invalid"].tolist() == [[False, False, True, True, False, True, True]]
    assert stop["rewards"].tolist() == [0.0] and stop["ticks"].tolist() == [0.0]
    assert stop["next_invalid"] is None


def test_a_chosen_stop_is_recorded() -> None:
    moves, state = recorded(3.5, [False] * 4, option=0)
    assert state[0].tolist() == [True, False, False, False]
    assert [m["hand_back"].tolist() for m in moves] == [[False], [True]]
    assert moves[1]["snapshots"].tolist() == [[True, False, False, False]]


def test_an_ended_episode_has_no_stop_and_no_next_mask() -> None:
    moves, _ = recorded(-1.0, [False] * 4, option=0, limit=1)
    assert len(moves) == 1
    assert moves[0]["ended"].tolist() == [True]
    assert not moves[0]["next_invalid"].any()


def test_nothing_to_do_records_nothing() -> None:
    moves, _ = recorded(-1.0, [True, True, False, False], option=0)
    assert moves == []


def test_recording_changes_neither_the_play_nor_the_return() -> None:
    rows, options = np.array([0, 2, 3]), np.array([0, 1, 0])
    plain_state = np.zeros((4, 4), dtype=bool)
    plain = runner(TestsEnvironment(9), 3.5).run(plain_state, rows, options)
    state, record = np.zeros((4, 4), dtype=bool), OptionTransitions(2)
    earned = runner(LearningTestsEnvironment(9), 3.5).run(state, rows, options, record=record)
    assert state.tolist() == plain_state.tolist()
    assert earned.discounted.tolist() == plain.discounted.tolist()
    assert record.count(0) == 4 and record.count(1) == 2


def test_epsilon_zero_is_greedy() -> None:
    state = np.zeros((1, 4), dtype=bool)
    runner(TestsEnvironment(9), 3.5).run(state, np.array([0]), np.array([0]),
                                         epsilon=np.zeros(1), rng=np.random.default_rng(0))
    assert state[0].tolist() == [True, False, False, False]


def test_exploring_follows_the_weights_and_never_stops_first() -> None:
    weights = [np.array([0.0, 1.0, 0.0, 0.0, 1.0]), None]
    for seed in range(20):
        state = np.zeros((1, 4), dtype=bool)
        earned = runner(TestsEnvironment(9), 3.5, weights).run(
            state, np.array([0]), np.array([0]), epsilon=np.ones(1),
            rng=np.random.default_rng(seed))
        assert state[0, 1]
        assert earned.steps[0] >= 1


def test_weights_on_invalid_actions_only_draw_uniformly() -> None:
    weights = [np.array([0.0, 0.0, 1.0, 0.0, 0.0]), None]
    first = set()
    for seed in range(20):
        state = np.zeros((1, 4), dtype=bool)
        runner(TestsEnvironment(1), -1.0, weights).run(
            state, np.array([0]), np.array([0]), epsilon=np.ones(1),
            rng=np.random.default_rng(seed))
        first.add(int(np.flatnonzero(state[0])[0]))
    assert first == {0, 1}


def test_recording_needs_a_learning_environment() -> None:
    with pytest.raises(TypeError):
        runner(TestsEnvironment(9), 0.0).run(np.zeros((1, 4), dtype=bool), np.array([0]),
                                             np.array([0]), record=OptionTransitions(2))


@pytest.mark.parametrize(("epsilon", "rng", "options"), [
    ([0.5], None, 2), ([0.5, 0.5], 0, 2), ([1.5], 0, 2), ([0.5], 0, 3)])
def test_bad_learning_calls_are_refused(epsilon: list[float], rng: int | None,
                                        options: int) -> None:
    with pytest.raises(ValueError):
        runner(LearningTestsEnvironment(9), 0.0).run(
            np.zeros((1, 4), dtype=bool), np.array([0]), np.array([0]),
            epsilon=np.array(epsilon),
            rng=None if rng is None else np.random.default_rng(rng),
            record=OptionTransitions(options))


@pytest.mark.parametrize("weights", [[None], [np.array([-1.0, 0, 0, 0, 0]), None]])
def test_bad_weights_are_refused(weights: list[np.ndarray | None]) -> None:
    with pytest.raises(ValueError):
        runner(TestsEnvironment(9), 0.0, weights)
