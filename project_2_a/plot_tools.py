"""Tools for plotting"""

import numpy as np

import matplotlib.pyplot as plt


def plot_histogram(values, feature_name, unit, filename, bins=25):
    """Plot and save a histogram for a numerical feature."""
    plt.figure()
    plt.hist(values, bins=bins)
    plt.title(f"Histogram of {feature_name}")
    plt.xlabel(f"{feature_name} [{unit}]")
    plt.ylabel("Frequency")
    plt.savefig(f"project_2_a_rebuild/figures/{filename}")
    plt.close()


def plot_categories(values, feature_name, filename):
    """Plot and save a frequency bar chart for a categorical feature."""
    categories, counts = np.unique(values, return_counts=True)

    plt.figure()
    plt.bar(categories, counts)
    plt.title(f"Frequency of {feature_name}")
    plt.xlabel(feature_name)
    plt.ylabel("Frequency")
    plt.savefig(f"project_2_a_rebuild/figures/{filename}")
    plt.close()


def plot_scatter(x, y, x_label, y_label, filename):
    """Plot and save two numerical features in a scatter plot."""
    plt.figure()
    plt.scatter(x, y)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.savefig(f"project_2_a_rebuild/figures/{filename}")
    plt.close()


def plot_pdf(pdf, edges, feature_name, unit, filename):
    """Plot and save a probability density function."""
    widths = np.diff(edges)

    plt.figure()
    plt.bar(edges[:-1], pdf, width=widths, align="edge")
    plt.xlabel(f"{feature_name} [{unit}]")
    plt.ylabel("Probability density")
    plt.title(f"PDF of {feature_name}")
    plt.savefig(f"project_2_a_rebuild/figures/{filename}")
    plt.close()


def plot_cdf(cdf, edges, feature_name, unit, filename):
    """Plot and save a cumulative distribution function."""
    plt.figure()
    plt.plot(edges[1:], cdf)
    plt.xlabel(f"{feature_name} [{unit}]")
    plt.ylabel("Cumulative probability")
    plt.title(f"CDF of {feature_name}")
    plt.savefig(f"project_2_a_rebuild/figures/{filename}")
    plt.close()


def plot_entropy(bin_numbers, entropy_values, feature_name, filename):
    """Plot and save entropy as a function of the number of bins."""
    plt.figure()
    plt.plot(bin_numbers, entropy_values)
    plt.xlabel("Number of bins")
    plt.ylabel("Entropy [bits]")
    plt.title(f"Entropy vs number of bins for {feature_name}")
    plt.savefig(f"project_2_a_rebuild/figures/{filename}")
    plt.close()