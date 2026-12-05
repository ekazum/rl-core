"""Tests of ``OptionTransitions``: per-option moves, handed over once."""

import numpy as np
import pytest

from rl_core import OptionTransitions


def steps(record: OptionTransitions, option: int, n: int) -> None:
    """Add ``n`` primitive steps of ``option``."""
    record.add_steps(option, np.zeros((n, 2)), np.arange(n), np.ones(n), np.ones(n),
                     np.ones((n, 2)), np.zeros((n, 3), dtype=bool), np.zeros(n, dtype=bool))


def test_moves_are_kept_per_option_in_order() -> None:
    record = OptionTransitions(2)
    steps(record, 0, 2)
    record.add_hand_backs(0, np.zeros((1, 2)), np.array([4]), np.zeros((1, 7), dtype=bool))
    steps(record, 1, 3)
    assert (record.count(0), record.count(1)) == (3, 3)
    moves = record.take(0)
    assert [m["hand_back"].tolist() for m in moves] == [[False, False], [True]]
    assert moves[0]["parent_invalid"] is None
    assert moves[1]["parent_invalid"].shape == (1, 7)
    assert moves[1]["next_snapshots"] is moves[1]["snapshots"]


def test_take_forgets() -> None:
    record = OptionTransitions(1)
    steps(record, 0, 2)
    record.take(0)
    assert record.count(0) == 0
    assert record.take(0) == []


def test_no_rows_adds_nothing() -> None:
    record = OptionTransitions(1)
    steps(record, 0, 0)
    assert record.take(0) == []


def test_columns_of_different_lengths_are_refused() -> None:
    with pytest.raises(ValueError):
        OptionTransitions(1).add_hand_backs(0, None, np.array([4, 4]),
                                            np.zeros((1, 7), dtype=bool))


@pytest.mark.parametrize("option", [-1, 2])
def test_an_unknown_option_is_refused(option: int) -> None:
    with pytest.raises(ValueError):
        OptionTransitions(2).count(option)


def test_no_options_is_refused() -> None:
    with pytest.raises(ValueError):
        OptionTransitions(0)
