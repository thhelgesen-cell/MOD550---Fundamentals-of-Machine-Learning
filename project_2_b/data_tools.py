"""Tools for downloading the real dataset."""

from pathlib import Path
from datetime import datetime

import pandas as pd
from ucimlrepo import fetch_ucirepo


# Task 12: Download real-world data


def download_data(dataset_id=551):
    """Download a UCI dataset, save it locally.

    Return the dataset as Dataframe.
    """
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
