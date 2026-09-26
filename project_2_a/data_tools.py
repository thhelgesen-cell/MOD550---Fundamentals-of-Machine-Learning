import numpy as np


def generate_dataset(n=500):
    """
    Generate a synthetic dataset representing pump operation.

    Parameters:
    n : int
        Number of observations to generate. Default is 500.

    Returns:
    dict
        Dictionary containing one categorical feature and five numerical
        features representing pump operating data.

    Notes:
    A fixed random seed is used to make the generated data reproducible.
    """

    np.random.seed(12)

    operating_mode = np.random.choice(
        ["low_flow", "normal_flow", "high_flow"],
        size=n
    )

    flow_rate = np.random.normal(
        loc=100,
        scale=5,
        size=n
    )

    flow_rate[operating_mode == "low_flow"] -= 8
    flow_rate[operating_mode == "high_flow"] += 8

    vibration = np.random.lognormal(
        mean=1,
        sigma=0.5,
        size=n
    )

    suction_pressure = np.random.normal(
        loc=3.0,
        scale=0.05,
        size=n
    )

    discharge_pressure = (
        10
        - 0.04 * (flow_rate - 100)
        + np.random.normal(0, 0.1, size=n)
    )

    bearing_temperature = np.random.normal(
        loc=65,
        scale=3,
        size=n
    )

    dataset = {
        "Operating mode": operating_mode,
        "Flow rate": flow_rate,
        "Vibration": vibration,
        "Suction pressure": suction_pressure,
        "Discharge pressure": discharge_pressure,
        "Bearing temperature": bearing_temperature
    }

    return dataset


dataset = generate_dataset()


def check_data(dataset):
    """
    Checks some basic requirements before the data is trusted.

    Assumes that:
    - all expected features should be present
    - the dataset should contain 500 observations
    - all features should have the same length
    - numerical features should contain numerical data
    - numerical data should not contain NaN
    - numerical values should be within accepted ranges
    - there should be no duplicate observations

    Does not check:
    - distributions
    - correlations
    - whether the data are realistic
    """

    report = {}

    # Check expected features
    expected_features = [
        "Operating mode",
        "Flow rate",
        "Vibration",
        "Suction pressure",
        "Discharge pressure",
        "Bearing temperature"
    ]

    report["features"] = all(
        feature in dataset for feature in expected_features
    )

    # Stop if a feature is missing
    if not report["features"]:
        print(report)
        return report

    # Check shape / number of observations
    report["shape"] = (
        len(dataset["Operating mode"]) == 500
        and len(dataset["Flow rate"]) == 500
        and len(dataset["Vibration"]) == 500
        and len(dataset["Suction pressure"]) == 500
        and len(dataset["Discharge pressure"]) == 500
        and len(dataset["Bearing temperature"]) == 500
    )

    # Check numerical types
    report["types"] = (
        np.issubdtype(dataset["Flow rate"].dtype, np.number)
        and np.issubdtype(dataset["Vibration"].dtype, np.number)
        and np.issubdtype(dataset["Suction pressure"].dtype, np.number)
        and np.issubdtype(dataset["Discharge pressure"].dtype, np.number)
        and np.issubdtype(dataset["Bearing temperature"].dtype, np.number)
    )

    # Check for NaN
    report["no_nan"] = (
        not np.any(np.isnan(dataset["Flow rate"]))
        and not np.any(np.isnan(dataset["Vibration"]))
        and not np.any(np.isnan(dataset["Suction pressure"]))
        and not np.any(np.isnan(dataset["Discharge pressure"]))
        and not np.any(np.isnan(dataset["Bearing temperature"]))
    )

    # Check ranges
    report["ranges"] = (
        np.all(
            (dataset["Flow rate"] >= 0)
            & (dataset["Flow rate"] <= 200)
        )
        and np.all(
            (dataset["Vibration"] >= 0)
            & (dataset["Vibration"] <= 50)
        )
        and np.all(
            (dataset["Suction pressure"] >= 0)
            & (dataset["Suction pressure"] <= 10)
        )
        and np.all(
            (dataset["Discharge pressure"] >= 0)
            & (dataset["Discharge pressure"] <= 20)
        )
        and np.all(
            (dataset["Bearing temperature"] >= 0)
            & (dataset["Bearing temperature"] <= 150)
        )
    )

    # Check for duplicate observations
    rows = list(zip(
        dataset["Operating mode"],
        dataset["Flow rate"],
        dataset["Vibration"],
        dataset["Suction pressure"],
        dataset["Discharge pressure"],
        dataset["Bearing temperature"]
    ))

    report["no_duplicates"] = len(rows) == len(set(rows))

    print(report)

    return report

report = check_data(dataset)