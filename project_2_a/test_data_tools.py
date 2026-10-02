"""Tests for functions found in data_tools.py."""

import numpy as np

from data_tools import synthetic_data, check_data


EXPECTED_COLUMNS = [
    "operating_mode",
    "flow_rate",
    "vibration",
    "suction_pressure",
    "discharge_pressure",
    "bearing_temperature",
]

VALID_RANGES = {
    "flow_rate": (50, 150),
    "vibration": (0, 20),
    "suction_pressure": (2.5, 3.5),
    "discharge_pressure": (7, 13),
    "bearing_temperature": (40, 90),
}


def test_valid_data():
    """Test that a valid generated dataset passes all integrity checks."""
    dataset = synthetic_data()

    report = check_data(dataset, EXPECTED_COLUMNS, VALID_RANGES)

    assert report["valid"]
    assert not report["errors"]


def test_nan():
    """Test that a NaN value is detected in the dataset."""
    dataset = synthetic_data()

    dataset["flow_rate"][0] = np.nan

    report = check_data(dataset, EXPECTED_COLUMNS, VALID_RANGES)

    assert not report["valid"]

# Task 3, also used in task 10


def test_impossible_value():
    """Test that an impossible numerical value is detected."""
    dataset = synthetic_data()

    dataset["flow_rate"][0] = -100

    report = check_data(dataset, EXPECTED_COLUMNS, VALID_RANGES)

    assert not report["valid"]


def test_missing_column():
    """Test that a missing feature is detected."""
    dataset = synthetic_data()

    del dataset["vibration"]

    report = check_data(dataset, EXPECTED_COLUMNS, VALID_RANGES)

    assert not report["valid"]


def test_duplicate():
    """Test that a duplicate observation is detected."""
    dataset = synthetic_data()

    dataset["operating_mode"][1] = dataset["operating_mode"][0]
    dataset["flow_rate"][1] = dataset["flow_rate"][0]
    dataset["vibration"][1] = dataset["vibration"][0]
    dataset["suction_pressure"][1] = dataset["suction_pressure"][0]
    dataset["discharge_pressure"][1] = dataset["discharge_pressure"][0]
    dataset["bearing_temperature"][1] = dataset["bearing_temperature"][0]

    report = check_data(dataset, EXPECTED_COLUMNS, VALID_RANGES)

    assert not report["valid"]
