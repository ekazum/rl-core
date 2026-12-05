"""Tests of ``DQNLearner``'s snapshots: the default copy, and a subclass adding to it."""

import queue
import threading
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from rl_core import CheckpointRequest, DQNBatch, DQNLearner


class Counter:
    """The telemetry the learner reports to."""

    transitions_pushed = 1

    def note_update(self, count: int) -> None:
        """Nothing to keep."""


class WithOthers(DQNLearner):
    """A learner whose snapshot also carries another network."""

    def _snapshot_state_dict(self) -> dict:
        return {"own": super()._snapshot_state_dict(), "others": {"x": 1}}


def snapshot(learner_class: type[DQNLearner]) -> dict:
    """The state dict of the snapshot one update writes."""
    q_online = nn.Linear(2, 3)
    batches: queue.Queue = queue.Queue()
    writes: queue.Queue = queue.Queue()

    def answer(_raw: object, future: Future) -> SimpleNamespace:
        future.set_result(torch.zeros(1, 3))
        return SimpleNamespace()

    def prepare(_raw: object) -> DQNBatch:
        return DQNBatch(
            states=torch.zeros(1, 2), next_states=torch.zeros(1, 2),
            actions=torch.tensor([0]), rewards=torch.tensor([1.0]),
            dones=torch.tensor([False]), is_weights=torch.ones(1), indices=np.array([0]))

    learner = learner_class(
        q_online, torch.optim.SGD(q_online.parameters(), lr=0.0), batches, queue.Queue(),
        queue.Queue(), writes, Counter(), threading.Lock(), threading.Event(),
        prepare=prepare, make_target_request=answer, gamma=0.9, lr_init=1e-3, lr_min=1e-3,
        max_updates=1, target_sync_every=1000, checkpoint_every=1)
    batches.put("batch")
    learner.run()
    return next(r.state_dict for r in _drain(writes) if isinstance(r, CheckpointRequest))


def _drain(writes: queue.Queue) -> list:
    """Everything the learner put on the write queue."""
    out = []
    while not writes.empty():
        out.append(writes.get_nowait())
    return out


def test_the_default_snapshot_is_a_cpu_copy_of_the_network() -> None:
    state = snapshot(DQNLearner)
    assert set(state) == {"weight", "bias"}
    assert state["weight"].device.type == "cpu"


def test_a_subclass_adds_to_the_snapshot() -> None:
    state = snapshot(WithOthers)
    assert set(state["own"]) == {"weight", "bias"}
    assert state["others"] == {"x": 1}
