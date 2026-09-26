import numpy as np

from stats_tools import (
    calculate_pdf, calculate_cdf, calculate_average,
    calculate_std, calculate_skewness, calculate_entropy
)


def test_pdf():
    """Unequal bin widths must give unit area, not unit sum of heights."""
    values = np.array([0.5, 1.5, 2.5, 3.5])
    pdf, edges = calculate_pdf(values, bins=[0, 1, 4])

    assert np.allclose(pdf, [0.25, 0.25])
    assert np.isclose(np.sum(pdf * np.diff(edges)), 1)


def test_cdf():
    """Check known cumulative probabilities and monotonicity."""
    values = np.array([0.5, 1.5, 2.5, 3.5])
    cdf, _ = calculate_cdf(values, bins=[0, 1, 4])

    assert np.allclose(cdf, [0, 0.25, 1])
    assert np.all(np.diff(cdf) >= 0)


def test_average_and_std():
    """Compare mean and population standard deviation with NumPy."""
    values = np.array([1, 2, 3, 4])

    assert np.isclose(calculate_average(values), np.mean(values))
    assert np.isclose(calculate_std(values), np.std(values))


def test_skewness():
    """Check symmetric data and a hand-calculated asymmetric example."""
    assert np.isclose(calculate_skewness([1, 2, 3]), 0)
    assert np.isclose(calculate_skewness([0, 0, 3]), 1 / np.sqrt(2))
    assert np.isnan(calculate_skewness([2, 2, 2]))


def test_entropy():
    """Equal probabilities give 2 bits; empty bins contribute zero."""
    assert np.isclose(calculate_entropy([0, 1, 2, 3], bins=4), 2)
    assert np.isclose(calculate_entropy([2, 2, 2], bins=4), 0)
    assert np.isclose(calculate_entropy([0, 0, 1, 1], bins=3), 1)
