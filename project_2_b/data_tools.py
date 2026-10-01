"""Tools for downloading and checking the real dataset."""

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo


# Task 12: Download real-world data

def download_data(dataset_id=551):
    """Download a UCI dataset, save it locally, and return it as a DataFrame."""

    data_folder = Path(__file__).parent / "data"
    data_folder.mkdir(exist_ok=True)

    data_path = data_folder / f"uci_{dataset_id}.csv"
    metadata_path = data_folder / f"uci_{dataset_id}_metadata.txt"

    if data_path.exists():
        print("Data already downloaded. Reading local file.")
        return pd.read_csv(data_path)

    print("Downloading data from UCI...")

    dataset = fetch_ucirepo(id=dataset_id)
    data = dataset.data.original.copy()

    data.to_csv(data_path, index=False)

    with open(metadata_path, "w", encoding="utf-8") as file:
        file.write(f"Downloaded: {datetime.now()}\n\n")
        file.write("Metadata:\n")
        file.write(str(dataset.metadata))
        file.write("\n\nVariables:\n")
        file.write(dataset.variables.to_string(index=False))

    print(f"Data saved to {data_path}")

    return data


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