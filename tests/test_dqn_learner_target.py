"""Tests of ``DQNLearner``'s target: the next-action mask and the discounting."""

import queue
import threading
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from rl_core import DQNBatch, DQNLearner

GAMMA = 0.9
ONLINE = [1.0, 5.0, 3.0]
TARGET = [10.0, 20.0, 30.0]


class Counter:
    """The telemetry the learner reports to."""

    transitions_pushed = 1

    def note_update(self, count: int) -> None:
        """Nothing to keep."""


def network(values: list[float]) -> nn.Linear:
    """Action values ``values`` in every state."""
    out = nn.Linear(2, 3)
    with torch.no_grad():
        out.weight.zero_()
        out.bias.copy_(torch.tensor(values))
    return out


def target_of(reward: float, done: bool = False, duration: float | None = None,
              invalid: list[bool] | None = None, discounted: bool = False) -> float:
    """The target one update computes, read through ``on_step``."""
    q_online, q_target = network(ONLINE), network(TARGET)
    batches: queue.Queue = queue.Queue()
    seen: list[float] = []

    def answer(_raw: object, future: Future) -> SimpleNamespace:
        future.set_result(q_target(torch.zeros(1, 2)).detach())
        return SimpleNamespace()

    def prepare(_raw: object) -> DQNBatch:
        return DQNBatch(
            states=torch.zeros(1, 2), next_states=torch.zeros(1, 2),
            actions=torch.tensor([0]), rewards=torch.tensor([reward]),
            dones=torch.tensor([done]), is_weights=torch.ones(1), indices=np.array([0]),
            durations=None if duration is None else torch.tensor([duration]),
            next_invalid=None if invalid is None else torch.tensor([invalid]))

    learner = DQNLearner(
        q_online, torch.optim.SGD(q_online.parameters(), lr=0.0), batches, queue.Queue(),
        queue.Queue(), None, Counter(), threading.Lock(), threading.Event(),
        prepare=prepare, make_target_request=answer, gamma=GAMMA, lr_init=1e-3, lr_min=1e-3,
        max_updates=1, target_sync_every=1000, rewards_discounted=discounted,
        on_step=lambda info: seen.append(float(info["target"][0])))
    batches.put("batch")
    learner.run()
    return seen[0]


def test_defaults_are_unchanged() -> None:
    assert target_of(1.0) == pytest.approx(1.0 + GAMMA * 20.0)
    assert target_of(1.0, duration=3.0) == pytest.approx(GAMMA ** 2 * (1.0 + GAMMA * 20.0))


def test_invalid_actions_are_not_bootstrapped() -> None:
    assert target_of(1.0, invalid=[False, True, False]) == pytest.approx(1.0 + GAMMA * 30.0)


def test_an_all_valid_mask_changes_nothing() -> None:
    assert target_of(1.0, invalid=[False] * 3) == pytest.approx(target_of(1.0))


def test_a_done_row_may_have_no_valid_action() -> None:
    assert target_of(1.0, done=True, invalid=[True] * 3) == pytest.approx(1.0)


def test_discounted_rewards_are_not_discounted_again() -> None:
    assert target_of(2.5, duration=3.0, discounted=True) == pytest.approx(
        2.5 + GAMMA ** 3 * 20.0)


def test_both_targets_agree_on_one_tick() -> None:
    assert target_of(1.0, duration=1.0, discounted=True) == pytest.approx(
        target_of(1.0, duration=1.0))
