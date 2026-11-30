"""Tests of ``OptionReturn``."""

import numpy as np
import pytest

from rl_core import OptionReturn

GAMMA = 0.9


def test_unit_steps_give_the_discounted_sum() -> None:
    earned = OptionReturn(1, GAMMA)
    for reward in (1.0, 2.0, 4.0):
        earned.add(np.array([0]), np.array([reward]), np.array([1.0]), np.array([False]))
    assert earned.discounted[0] == pytest.approx(1.0 + GAMMA * 2.0 + GAMMA ** 2 * 4.0)
    assert earned.total[0] == pytest.approx(7.0)
    assert earned.ticks[0] == 3.0
    assert earned.steps[0] == 3


def test_one_long_step_matches_the_smdp_target_term() -> None:
    earned = OptionReturn(1, GAMMA)
    earned.add(np.array([0]), np.array([2.0]), np.array([4.0]), np.array([True]))
    assert earned.discounted[0] == pytest.approx(GAMMA ** 3 * 2.0)
    assert earned.ended[0]


def test_rows_accumulate_apart() -> None:
    earned = OptionReturn(3, GAMMA)
    earned.add(np.array([0, 2]), np.array([1.0, 5.0]), np.array([1.0, 2.0]),
               np.array([False, False]))
    earned.add(np.array([2]), np.array([1.0]), np.array([1.0]), np.array([True]))
    assert earned.steps.tolist() == [1, 0, 2]
    assert earned.ticks.tolist() == [1.0, 0.0, 3.0]
    assert earned.ended.tolist() == [False, False, True]
    assert earned.discounted[2] == pytest.approx(GAMMA * 5.0 + GAMMA ** 2 * 1.0)


def test_gamma_out_of_range_is_refused() -> None:
    with pytest.raises(ValueError):
        OptionReturn(1, 0.0)
