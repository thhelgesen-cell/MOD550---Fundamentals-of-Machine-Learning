"""Tests for the fridge management program."""

from tools import Fridge, total_power_usage


def test_fridge_power_level():
    """Test the fridge power levels for different temperatures."""

    fridge = Fridge(276, False)
    assert fridge.get_power_level() == 0

    fridge = Fridge(278, False)
    assert fridge.get_power_level() == 1

    fridge = Fridge(280, False)
    assert fridge.get_power_level() == 2

    fridge = Fridge(282, False)
    assert fridge.get_power_level() == 3


def test_fridge_door_open():
    """Test that an open door gives maximum power."""

    fridge = Fridge(276, True)
    assert fridge.get_power_level() == 3


def test_total_power_usage():
    """Test the calculation of total power usage."""

    power_values = [0, 1, 2, 3, 2]
    assert total_power_usage(power_values) == 8
