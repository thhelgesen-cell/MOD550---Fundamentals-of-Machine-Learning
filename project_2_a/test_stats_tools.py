"""Test for the statistical tools."""

import numpy as np

from scipy.stats import (
    skew, entropy,
)

from stats_tools import (
    calculate_mean, calculate_std, calculate_skewness,
    calculate_pdf, calculate_cdf, calculate_entropy,
    calculate_kl_divergence,
)


def test_mean():
    """check mean against NumPy."""
    values = np.array([1, 2, 3, 4, 5])

    assert np.isclose(calculate_mean(values), np.mean(values))


def test_std():
    """Check standard deviation against NumPy."""
    values = np.array([1, 2, 3, 4, 5])

    assert np.isclose(calculate_std(values), np.std(values))


def test_skewness():
    """Check skewness against SciPy."""
    values = np.array([1, 2, 3, 4, 5, 10])

    assert np.isclose(calculate_skewness(values), skew(values))


def test_entropy():
    """Cjeck entropy against SciPy."""
    values = np.array([0, 1, 2, 3])

    counts, _ = np.histogram(values, bins=4)
    probabilities = counts / len(values)

    assert np.isclose(
        calculate_entropy(values, bins=4),
        entropy(probabilities, base=2)
    )

# Task 4, also used in task 10


def test_pdf():
    """Check that the total PDF area is 1."""
    values = np.array([1, 2, 3, 4])

    pdf, edges = calculate_pdf(values, bins=4)
    widths = np.diff(edges)
    area = np.sum(pdf * widths)

    assert np.isclose(area, 1.0)

# Task 4, also used in task 10


def test_cdf():
    """Check that the CDF increase and ends at 1."""
    values = np.array([1, 2, 3, 4])

    cdf, _ = calculate_cdf(values, bins=4)

    assert np.all(np.diff(cdf) >= 0)
    assert np.isclose(cdf[-1], 1.0)


def test_kl_divergence():
    """Check KL divergence for two simple distributions."""
    p = np.array([0.5, 0.5])
    q = np.array([0.25, 0.75])

    result = calculate_kl_divergence(p, q)

    expected = (
        0.5 * np.log2(0.5 / 0.25)
        + 0.5 * np.log2(0.5 / 0.75)
    )

    assert np.isclose(result, expected)
