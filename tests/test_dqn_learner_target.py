"""Tests of ``DQNLearner``'s target: the next-action mask and the discounting.

Also the two hooks a learner of several agents uses: ``STOPS_AT_MAX_UPDATES``
and ``QTargetWorker._values``; and ``target_future``, a target sent ahead.
"""

import queue
import threading
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ai_runtime.thread_stages import SHUTDOWN_SENTINEL
from torch import nn

from rl_core import DQNBatch, DQNLearner, QTargetWorker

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


class LearnsOn(DQNLearner):
    """A learner of several, which another stops."""

    STOPS_AT_MAX_UPDATES = False


def one_row(_raw: object) -> DQNBatch:
    """A one-row batch: action 0, reward 1, not done."""
    return DQNBatch(
        states=torch.zeros(1, 2), next_states=torch.zeros(1, 2),
        actions=torch.tensor([0]), rewards=torch.tensor([1.0]),
        dones=torch.tensor([False]), is_weights=torch.ones(1), indices=np.array([0]))


def answer_target(future: Future) -> SimpleNamespace:
    """Answer ``future`` with ``TARGET``'s values at once; the request itself is empty."""
    future.set_result(network(TARGET)(torch.zeros(1, 2)).detach())
    return SimpleNamespace()


def updates_done(learner_class: type[DQNLearner], batches_given: int) -> int:
    """Updates a learner with ``max_updates=2`` makes from ``batches_given`` batches, then a sentinel."""
    q_online = network(ONLINE)
    batches: queue.Queue = queue.Queue()
    learner = learner_class(
        q_online, torch.optim.SGD(q_online.parameters(), lr=0.0), batches, queue.Queue(),
        queue.Queue(), None, Counter(), threading.Lock(), threading.Event(),
        prepare=one_row, make_target_request=lambda _raw, future: answer_target(future),
        gamma=GAMMA, lr_init=1e-3, lr_min=1e-4,
        lr_schedule="linear", max_updates=2, target_sync_every=1000)
    for _ in range(batches_given):
        batches.put("batch")
    batches.put(SHUTDOWN_SENTINEL)
    learner.run()
    return learner.updates


def test_a_learner_stops_at_max_updates() -> None:
    assert updates_done(DQNLearner, 4) == 2


def test_a_learner_of_several_learns_on_past_max_updates() -> None:
    assert updates_done(LearnsOn, 4) == 4


def targets_with_future(ahead: list[Future | None]) -> tuple[list[float], int]:
    """One update per entry of ``ahead`` (a target sent ahead, or ``None``): the targets
    computed and how many requests the learner sent itself."""
    q_online = network(ONLINE)
    batches: queue.Queue = queue.Queue()
    sent: list[object] = []
    seen: list[float] = []

    def answer(raw: object, future: Future) -> SimpleNamespace:
        sent.append(raw)
        return answer_target(future)

    def sent_ahead(raw: int) -> Future | None:
        return ahead[raw]

    learner = DQNLearner(
        q_online, torch.optim.SGD(q_online.parameters(), lr=0.0), batches, queue.Queue(),
        queue.Queue(), None, Counter(), threading.Lock(), threading.Event(),
        prepare=one_row, make_target_request=answer, gamma=GAMMA, lr_init=1e-3, lr_min=1e-3,
        target_sync_every=1000, target_future=sent_ahead,
        on_step=lambda info: seen.append(float(info["target"][0])))
    for i in range(len(ahead)):
        batches.put(i)
    batches.put(SHUTDOWN_SENTINEL)
    learner.run()
    return seen, len(sent)


def test_a_target_sent_ahead_is_used_and_not_requested_again() -> None:
    early: Future = Future()
    early.set_result(torch.tensor([[0.0, 7.0, 0.0]]))
    seen, sent = targets_with_future([early])
    assert (seen, sent) == ([pytest.approx(1.0 + GAMMA * 7.0)], 0)


def test_a_batch_without_one_is_requested_as_before() -> None:
    early: Future = Future()
    early.set_result(torch.tensor([[0.0, 7.0, 0.0]]))
    seen, sent = targets_with_future([None, early])
    assert (seen, sent) == ([pytest.approx(1.0 + GAMMA * 20.0), pytest.approx(1.0 + GAMMA * 7.0)], 1)


class Doubled(QTargetWorker):
    """Changes every value it serves, through the ``_values`` hook."""

    def _values(self, request) -> torch.Tensor:
        return 2.0 * super()._values(request)


@pytest.mark.parametrize(("worker_class", "scale"), [(QTargetWorker, 1.0), (Doubled, 2.0)])
def test_a_target_worker_serves_its_values(worker_class: type[QTargetWorker],
                                           scale: float) -> None:
    requests: queue.Queue = queue.Queue()
    worker = worker_class(network(TARGET), requests, torch.device("cpu"), threading.Event())
    response: Future = Future()
    requests.put(SimpleNamespace(inputs=torch.zeros(1, 2), response=response))
    requests.put(SHUTDOWN_SENTINEL)
    worker.run()
    assert response.result(timeout=1).tolist() == [[scale * v for v in TARGET]]
