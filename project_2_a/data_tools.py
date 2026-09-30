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
        ["low_flow", "normal_flow", "high_flow"],
        size=n,
    )

    flow_rate = np.zeros(n)

    for i in range(n):
        if operating_mode[i] == "low_flow":
            average_flow = 80

        elif operating_mode[i] == "normal_flow":
            average_flow = 100

        else:
            average_flow = 120

        flow_rate[i] = np.random.normal(
            loc=average_flow,
            scale=5
        )

    vibration = np.random.lognormal(
        mean=1,
        sigma=0.5,
        size=n
        )

    suction_pressure = np.random.normal(
        loc=3,
        scale=0.05,
        size=n
        )

    discharge_pressure = (
        10
        - 0.04 * (flow_rate - 100)
        + np.random.normal(
            loc=0,
            scale=0.1,
            size=n,
            )
    )
    bearing_temperature = np.random.normal(
            loc=65,
            scale=3,
            size=n
    )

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
            values = dataset[column]

            lower = valid_ranges[column][0]
            upper = valid_ranges[column][1]

            for value in values:

                if np.isnan(value):
                    errors.append(f"NaN found in: {column}")
                    break

                if value < lower or value > upper:
                    errors.append(f"Invalid value in: {column}")
                    break

    # Make a list of complete observations.
    rows = []

    if len(dataset) > 0:
        columns = list(dataset)
        first_column = columns[0]
        number_of_rows = len(dataset[first_column])

        for i in range(number_of_rows):
            row = []

            for column in dataset:
                row.append(dataset[column][i])

            if row in rows:
                errors.append("Duplicate observation found.")
                break

            rows.append(row)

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
