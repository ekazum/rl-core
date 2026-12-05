"""Tests of ``LivePolicy``: greedy on valid actions, refreshed from the learner."""

import numpy as np
import pytest
import torch
from torch import nn

from rl_core import LivePolicy


def network(values: list[float]) -> nn.Linear:
    """Action values ``values`` in every state."""
    out = nn.Linear(2, 3)
    with torch.no_grad():
        out.weight.zero_()
        out.bias.copy_(torch.tensor(values))
    return out


def test_act_takes_the_best_valid_action() -> None:
    live = LivePolicy(network([1.0, 3.0, 2.0]), torch.device("cpu"))
    actions = live.act(np.zeros((2, 2), dtype=np.float32),
                       np.array([[False, False, False], [False, True, False]]))
    assert actions.tolist() == [1, 2]


def test_refresh_loads_the_learners_weights() -> None:
    live = LivePolicy(network([1.0, 3.0, 2.0]), torch.device("cpu"))
    learner = network([5.0, 0.0, 0.0])
    live.refresh(learner.state_dict())
    assert live.act(np.zeros((1, 2), dtype=np.float32), np.zeros((1, 3), dtype=bool)) == [0]
    assert live.refreshes == 1
    assert all(p.requires_grad for p in learner.parameters())


def test_a_row_without_a_valid_action_is_refused() -> None:
    live = LivePolicy(network([1.0, 3.0, 2.0]), torch.device("cpu"))
    with pytest.raises(ValueError):
        live.act(np.zeros((1, 2), dtype=np.float32), np.ones((1, 3), dtype=bool))
