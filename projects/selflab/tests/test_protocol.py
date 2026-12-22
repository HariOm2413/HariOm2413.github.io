import pytest
from selflab.protocol import Dispense, Incubate, Protocol, ProtocolError, Read


def ok():
    return [Dispense("enzyme", "A1", 10), Incubate(30, 37), Read(("A1",))]


def test_valid():
    Protocol("p", ok()).validate()


@pytest.mark.parametrize("steps,fragment", [
    ([Dispense("x", "Z9", 10)] + ok()[1:], "invalid well"),
    ([Dispense("x", "A1", 0.1)] + ok()[1:], "outside"),
    ([Dispense("x", "A1", 100), Dispense("y", "A1", 100), Dispense("z", "A1", 50)] + ok()[1:], "overfilled"),
    ([Read(("A1",)), Dispense("x", "A1", 10), Incubate(30, 37)], "read before"),
    ([Dispense("x", "A1", 10), Incubate(30, 99), Read(("A1",))], "not allowed"),
    ([Dispense("x", "A1", 10), Incubate(30, 37), Read(("B2",))], "empty"),
    ([Dispense("x", "A1", 10), Incubate(30, 37)], "never reads"),
])
def test_rejects(steps, fragment):
    with pytest.raises(ProtocolError, match=fragment):
        Protocol("p", steps).validate()
