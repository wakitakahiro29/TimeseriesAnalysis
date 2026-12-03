
from conftest import frame
from tsmini import Change, Increment, SimpleReturn


def test_increment_kinds():
    assert issubclass(Change, Increment) and issubclass(SimpleReturn, Increment)
    r = SimpleReturn(frame([0.01, -0.02]))
    assert r.time_power == 1 and r.period == (-1, 0)
