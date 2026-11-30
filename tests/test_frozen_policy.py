"""Tests of ``FrozenPolicy``."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from rl_core import FrozenPolicy

CPU = torch.device("cpu")


def snapshot(path: Path) -> nn.Linear:
    """A stored 3 -> 4 network; returns it."""
    network = nn.Linear(3, 4)
    torch.save({"q_online_state_dict": network.state_dict(), "input_dim": 3}, path)
    return network


def test_act_takes_the_best_valid_action() -> None:
    network = nn.Linear(3, 3, bias=False)
    with torch.no_grad():
        network.weight.copy_(torch.eye(3))
    policy = FrozenPolicy(network, CPU)
    observations = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=np.float32)
    invalid = np.array([[False, False, False], [False, False, True]])
    assert policy.act(observations, invalid).tolist() == [2, 1]


def test_a_row_without_a_valid_action_is_refused() -> None:
    with pytest.raises(ValueError):
        FrozenPolicy(nn.Linear(3, 2), CPU).act(np.zeros((1, 3)), np.ones((1, 2), dtype=bool))


def test_the_network_is_frozen() -> None:
    network = nn.Linear(3, 2)
    FrozenPolicy(network, CPU)
    assert not network.training
    assert not any(p.requires_grad for p in network.parameters())


def test_load_restores_the_weights(tmp_path: Path) -> None:
    path = tmp_path / "best.pt"
    stored = snapshot(path)
    loaded = nn.Linear(3, 4)
    FrozenPolicy.load(path, loaded, CPU, dims={"input_dim": 3},
                      sha256=FrozenPolicy.file_hash(path))
    assert torch.equal(stored.weight, loaded.weight)


def test_load_refuses_a_replaced_file(tmp_path: Path) -> None:
    path = tmp_path / "best.pt"
    snapshot(path)
    pinned = FrozenPolicy.file_hash(path)
    snapshot(path)
    with pytest.raises(ValueError, match="pinned"):
        FrozenPolicy.load(path, nn.Linear(3, 4), CPU, sha256=pinned)


def test_load_refuses_other_dims(tmp_path: Path) -> None:
    path = tmp_path / "best.pt"
    snapshot(path)
    with pytest.raises(ValueError, match="input_dim"):
        FrozenPolicy.load(path, nn.Linear(3, 4), CPU, dims={"input_dim": 5})
