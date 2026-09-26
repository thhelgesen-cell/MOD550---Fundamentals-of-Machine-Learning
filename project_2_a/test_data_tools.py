import numpy as np


from data_tools import generate_dataset, check_data


def test_valid_data():
    """Test that a valid generated dataset passes all integrity checks."""
    dataset = generate_dataset()

    report = check_data(dataset)

    assert report["features"] == True
    assert report["shape"] == True
    assert report["types"] == True
    assert report["no_nan"] == True
    assert report["ranges"] == True
    assert report["no_duplicates"] == True


def test_nan():
    """Test that a NaN value is detected in the dataset."""
    dataset = generate_dataset()

    dataset["Flow rate"][0] = np.nan

    report = check_data(dataset)

    assert report["no_nan"] == False


def test_impossible_value():
    """Test that an impossible numerical value is detected."""
    dataset = generate_dataset()

    dataset["Flow rate"][0] = -100

    report = check_data(dataset)

    assert report["ranges"] == False


def test_missing_column():
    """Test that a missing feature is detected."""
    dataset = generate_dataset()

    del dataset["Vibration"]

    report = check_data(dataset)

    assert report["features"] == False


def test_duplicate():
    """Test that a duplicate observation is detected."""
    dataset = generate_dataset()

    dataset["Operating mode"][1] = dataset["Operating mode"][0]
    dataset["Flow rate"][1] = dataset["Flow rate"][0]
    dataset["Vibration"][1] = dataset["Vibration"][0]
    dataset["Suction pressure"][1] = dataset["Suction pressure"][0]
    dataset["Discharge pressure"][1] = dataset["Discharge pressure"][0]
    dataset["Bearing temperature"][1] = dataset["Bearing temperature"][0]

    report = check_data(dataset)

    assert report["no_duplicates"] == False