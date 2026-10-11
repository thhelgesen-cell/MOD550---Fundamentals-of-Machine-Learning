
"""Basic checks for Task 1 data-generation requirements."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate_data import check_dataset, generate_dataset  # noqa: E402


def test_reproducibility():
    """Fixed seed produces identical data."""
    a = generate_dataset(seed=12)
    b = generate_dataset(seed=12)
    assert a.equals(b)


def test_assignment_requirements():
    """Main constraints are satisfied at the default parameters."""
    data = generate_dataset()
    class_summary, categories, sign_rates = check_dataset(data)

    assert len(data) == 1200
    assert class_summary.loc[1, "count"] == 300
    assert categories.loc["A", 1] == 3
    assert 0.8 < sign_rates.loc[1] < 1.0
    assert 0 < sign_rates.loc[0] < 0.2
    assert np.isfinite(data[["f1", "f2", "f3", "f4"]].to_numpy()).all()
