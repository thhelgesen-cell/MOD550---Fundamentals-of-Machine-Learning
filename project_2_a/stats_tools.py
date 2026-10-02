"""Statistical tools for numerical data."""

import numpy as np


def calculate_mean(values):
    """Calculate and return the mean of numerical data."""
    return np.mean(values)


def calculate_std(values):
    """Calculate the standard deviation without using NumPy std.

    First calculate the variance, then the square root of the variance.
    """
    values = np.array(values)
    mean = calculate_mean(values)
    variance = np.sum((values - mean) ** 2) / len(values)
    return np.sqrt(variance)


def calculate_skewness(values):
    """Calculate and return the skewness (Sk) of the numerical data.

    Sk = 0 indicates a symmetric distribution.
    Sk < 0 indicates a left tail.
    Sk > 0 indicates a right tail.
    Returns NaN if std = 0.
    """
    values = np.array(values)
    mean = calculate_mean(values)
    std = calculate_std(values)

    if std == 0:
        return np.nan

    return np.sum((values - mean)**3) / (len(values) * (std)**3)


def calculate_pdf(values, bins=25):
    """Calculate a histogram-based probability density function (pdf).

    The density is normalized so that the total area under the histogram
    is equal to 1.
    """
    counts, edges = np.histogram(values, bins=bins)
    widths = np.diff(edges)
    pdf = counts / (len(values) * widths)

    return pdf, edges


def calculate_cdf(values, bins=25):
    """Calculate a histogram-based cumulative distribution function.

    The data are divided into bins, converted to probabilities,
    and accumulated from left to right.
    """
    counts, edges = np.histogram(values, bins=bins)
    probabilities = counts / len(values)
    cdf = np.cumsum(probabilities)

    return cdf, edges


def calculate_entropy(values, bins=25):
    """Calculate the Shannon entropy of histogram porbabilities.

    Base-2 log used, so the entropy is measured in bits.
    Probabilities equal to 0 are excluded before calculating the logarithm.
    """
    counts, _ = np.histogram(values, bins=bins)
    probabilities = counts / len(values)
    probabilities = probabilities[probabilities > 0]
    entropy = -np.sum(probabilities * np.log2(probabilities))

    return entropy


def calculate_kl_divergence(p, q):
    """Calculate KL divergence between two probability distributions.

    A small epsilon is used when q is zero to avoid division by zero.
    This makes the KL divergence finite, but slightly changes the original
    distribution and therefore gives an approximate value.
    """
    epsilon = 1e-12
    kl_divergence = 0

    for p_i, q_i in zip(p, q):
        if p_i == 0:
            continue

        if q_i == 0:
            q_i = epsilon

        kl_divergence += p_i * np.log2(p_i / q_i)

    return kl_divergence


def standardize(values):
    """Standardize values to mean 0 and standard deviation 1."""
    mean = calculate_mean(values)
    std = calculate_std(values)

    return (values - mean) / std


def histogram_probabilities(values, bin_edges):
    """Calculate probabilities for values using given histogram bins."""
    counts, _ = np.histogram(values, bins=bin_edges)

    probabilities = counts / len(values)

    return probabilities


def gaussian_probabilities(bin_edges, mean, std):
    """Calculate Gaussian probabilities for given histogram bins."""
    bin_centers = (
        bin_edges[:-1] + bin_edges[1:]
    ) / 2

    bin_widths = np.diff(bin_edges)

    gaussian_pdf = (
        1 / (std * np.sqrt(2 * np.pi))
        * np.exp(
            -0.5 * ((bin_centers - mean) / std) ** 2
        )
    )

    probabilities = gaussian_pdf * bin_widths

    probabilities = probabilities / np.sum(probabilities)

    return probabilities
