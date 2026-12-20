"""The real perception and line follower driving a drawn car round a drawn circle."""
import numpy as np
import pytest

from mustang.controllers import LineFollower
from virtual_track import drive


@pytest.mark.parametrize("direction", [1, -1])
def test_line_follower_stays_on_a_circle_with_delayed_commands(direction):
    errors, laps = drive(LineFollower(), direction, ticks=160, delay=3, start_offset=30)
    assert laps > 0.35                       # it keeps going round, the right way
    assert np.abs(errors[80:]).max() < 25    # and settles onto the tape from 30 px off it
