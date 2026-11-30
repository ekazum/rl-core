"""Tests of ``OptionRunner`` on two hand-made options."""

import numpy as np
import pytest
import torch
from torch import nn

from option_fixtures import TestsEnvironment
from rl_core import FrozenPolicy, OptionRunner

GAMMA = 0.9


def policy(values: list[float]) -> FrozenPolicy:
    """A policy whose action values are ``values`` in every state."""
    network = nn.Linear(4, 5)
    with torch.no_grad():
        network.weight.zero_()
        network.bias.copy_(torch.tensor(values))
    return FrozenPolicy(network, torch.device("cpu"))


def runner(env: TestsEnvironment, stop_value: float) -> OptionRunner[np.ndarray]:
    """Both options prefer lower test numbers; ``stop_value`` places stop among them."""
    values = [4.0, 3.0, 2.0, 1.0, stop_value]
    return OptionRunner(env, [policy(values), policy(values)], GAMMA)


def test_an_option_takes_its_own_tests_until_none_is_left() -> None:
    env, state = TestsEnvironment(limit=9), np.zeros((1, 4), dtype=bool)
    earned = runner(env, -1.0).run(state, np.array([0]), np.array([1]))
    assert state[0].tolist() == [False, False, True, True]
    assert earned.discounted[0] == pytest.approx(3.0 + GAMMA * 4.0)
    assert earned.total[0] == pytest.approx(7.0)
    assert earned.ticks[0] == 2.0
    assert not earned.ended[0]


def test_stop_is_masked_on_the_first_step_only() -> None:
    env, state = TestsEnvironment(limit=9), np.zeros((1, 4), dtype=bool)
    earned = runner(env, 9.0).run(state, np.array([0]), np.array([0]))
    assert state[0].tolist() == [True, False, False, False]
    assert earned.steps[0] == 1


def test_the_limit_ends_the_episode_inside_the_call() -> None:
    env, state = TestsEnvironment(limit=1), np.zeros((1, 4), dtype=bool)
    earned = runner(env, -1.0).run(state, np.array([0]), np.array([0]))
    assert earned.ended[0]
    assert earned.steps[0] == 1


def test_a_row_with_nothing_left_hands_back_at_once() -> None:
    env, state = TestsEnvironment(limit=9), np.array([[True, True, False, False]])
    earned = runner(env, -1.0).run(state, np.array([0]), np.array([0]))
    assert earned.steps[0] == 0
    assert earned.ticks[0] == 0.0
    assert env.batches == []


def test_rows_of_different_options_step_together() -> None:
    env, state = TestsEnvironment(limit=9), np.zeros((4, 4), dtype=bool)
    state[3] = [True, False, False, False]
    earned = runner(env, -1.0).run(state, np.array([0, 2, 3]), np.array([0, 1, 0]))
    assert state.tolist() == [[True, True, False, False], [False] * 4,
                              [False, False, True, True], [True, True, False, False]]
    assert earned.steps.tolist() == [2, 2, 1]
    assert env.batches == [3, 2]


def test_running_again_continues_where_the_row_stands() -> None:
    env, state = TestsEnvironment(limit=9), np.zeros((1, 4), dtype=bool)
    both = runner(env, 9.0)
    both.run(state, np.array([0]), np.array([0]))
    both.run(state, np.array([0]), np.array([0]))
    assert state[0].tolist() == [True, True, False, False]


def test_no_rows_is_no_work() -> None:
    env = TestsEnvironment(limit=9)
    earned = runner(env, 0.0).run(np.zeros((1, 4), dtype=bool), np.array([], dtype=np.int64),
                                  np.array([], dtype=np.int64))
    assert earned.steps.size == 0


@pytest.mark.parametrize(("rows", "options"), [([0], [2]), ([1, 0], [0, 0]), ([0, 0], [0, 0]),
                                               ([0], [0, 1])])
def test_bad_calls_are_refused(rows: list[int], options: list[int]) -> None:
    with pytest.raises(ValueError):
        runner(TestsEnvironment(limit=9), 0.0).run(
            np.zeros((2, 4), dtype=bool), np.array(rows), np.array(options))
