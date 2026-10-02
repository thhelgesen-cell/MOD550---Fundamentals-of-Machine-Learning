"""Tools for both generating and checking datasets."""

import numpy as np


def synthetic_data(n=500):
    """Generate a multidimensional dataset based on pump operations.

    The dataset consists of (chosen) n observations,
    where each observation has a catagorical variable,
    and 5 different numerical features.
    """
    np.random.seed(12)

    operating_mode = np.random.choice(
        ["low_flow", "normal_flow", "high_flow"], size=n,
    )

    average_flow = np.select(
        [operating_mode == "low_flow", operating_mode == "normal_flow"],
        [80, 100], default=120,
    )
    flow_rate = np.random.normal(loc=average_flow, scale=5)

    vibration = np.random.lognormal(mean=1, sigma=0.5, size=n)

    suction_pressure = np.random.normal(loc=3, scale=0.05, size=n)

    discharge_pressure = (
        10
        - 0.04 * (flow_rate - 100)
        + np.random.normal(loc=0, scale=0.1, size=n)
    )
    bearing_temperature = np.random.normal(loc=65, scale=3, size=n)

    dataset = {
        "operating_mode": operating_mode,
        "flow_rate": flow_rate,
        "vibration": vibration,
        "suction_pressure": suction_pressure,
        "discharge_pressure": discharge_pressure,
        "bearing_temperature": bearing_temperature
    }

    return dataset


def check_data(dataset, expected_columns, valid_ranges):
    """Check missing columns, NaN, ranges and duplicate observations.

    Assumes a non-empty dictionary of non-empty, one-dimensional
    NumPy arrays. All columns must have the same length.
    Columns listed in valid_ranges must contain numbers.

    Does not check empty data, column lengths, data types,
    category names or physical relationships between features.
    Reports the first NaN or range problem in each numerical column.
    Duplicate checking assumes rows without NaN.
    """
    errors = []

    # Check for missing columns.
    for column in expected_columns:
        if column not in dataset:
            errors.append(f"Missing column: {column}")

    # Check the numerical columns.
    for column in valid_ranges:

        if column in dataset:
            values = np.asarray(dataset[column])
            lower, upper = valid_ranges[column]
            invalid = np.flatnonzero(
                np.isnan(values) | (values < lower) | (values > upper)
            )
            # Preserve the first error per column, including NaN/range order.
            if invalid.size:
                if np.isnan(values[invalid[0]]):
                    errors.append(f"NaN found in: {column}")
                else:
                    errors.append(f"Invalid value in: {column}")

    # Remember complete observations already seen.
    rows = set()

    if len(dataset) > 0:
        columns = list(dataset)
        first_column = columns[0]
        number_of_rows = len(dataset[first_column])

        for i in range(number_of_rows):
            row = tuple(dataset[column][i] for column in columns)

            if row in rows:
                errors.append("Duplicate observation found.")
                break

            rows.add(row)

    report = {
        "valid": len(errors) == 0,
        "errors": errors
    }

    if report["valid"]:
        print("Data check passed.")
    else:
        print("Data check failed:")

        for error in errors:
            print(error)

    return report
