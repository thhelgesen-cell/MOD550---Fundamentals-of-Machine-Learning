import numpy as np


def calculate_pdf(values, bins=20):
    """Return histogram density and edges. Assumes finite, non-empty data.

    Density times bin width sums to 1. Bins can be a number or edges
    covering all observations.
    """
    counts, edges = np.histogram(values, bins=bins)
    widths = np.diff(edges)
    pdf = counts / (len(values) * widths)

    return pdf, edges


def calculate_cdf(values, bins=20):
    """Return cumulative probabilities at histogram edges, starting at 0.

    Assumes finite, non-empty data and bins covering all observations.
    """
    counts, edges = np.histogram(values, bins=bins)
    probabilities = counts / len(values)
    cdf = np.concatenate(([0], np.cumsum(probabilities)))

    return cdf, edges


def calculate_average(values):
    """Return the arithmetic mean of finite, non-empty numerical data."""
    return np.sum(values) / len(values)


def calculate_std(values):
    """Return population standard deviation (divide by N, not N - 1)."""
    values = np.asarray(values)
    average = calculate_average(values)
    variance = np.sum((values - average) ** 2) / len(values)

    return np.sqrt(variance)


def calculate_skewness(values):
    """Calculate the skewness of numerical data.

    Assumes finite, non-empty data. Constant data return NaN because
    skewness is undefined when the standard deviation is zero.
    """
    values = np.asarray(values)
    average = calculate_average(values)
    std = calculate_std(values)

    if std == 0:
        return np.nan

    return np.sum(((values - average) / std) ** 3) / len(values)


def calculate_entropy(values, bins=20):
    """Return histogram Shannon entropy in bits using logarithm base 2.

    Zero probabilities are skipped because their contribution is 0.
    Assumes finite, non-empty data and bins covering all observations.
    Uses bin probabilities, not probability densities.
    """
    counts, _ = np.histogram(values, bins=bins)
    probabilities = counts / len(values)
    probabilities = probabilities[probabilities > 0]

    return -np.sum(probabilities * np.log2(probabilities))
