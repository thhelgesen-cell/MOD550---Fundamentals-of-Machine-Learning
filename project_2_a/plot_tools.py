from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_figure(filename):
    """Save the current figure in figures/ beside this file and close it."""
    folder = Path(__file__).parent / "figures"
    folder.mkdir(exist_ok=True)
    plt.tight_layout()
    plt.savefig(folder / filename)
    plt.close()


def plot_pdf(pdf, edges, feature, unit, filename):
    """Plot a histogram density with labelled axes and save it."""
    plt.figure()
    plt.bar(edges[:-1], pdf, width=np.diff(edges), align="edge",
            edgecolor="black")
    plt.xlabel(f"{feature} ({unit})")
    plt.ylabel(f"Probability density (1/({unit}))")
    plt.title(feature)
    save_figure(filename)


def plot_cdf(cdf, edges, feature, unit, filename):
    """Plot the cumulative distribution function and save the figure."""
    plt.figure()
    plt.plot(edges, cdf)
    plt.xlabel(f"{feature} ({unit})")
    plt.ylabel("Cumulative probability")
    plt.ylim(0, 1.05)
    plt.title(feature)
    save_figure(filename)


def plot_categories(values, feature, filename):
    """Plot the number of observations in each category."""
    categories, counts = np.unique(values, return_counts=True)
    plt.figure()
    plt.bar(categories, counts)
    plt.xlabel(feature)
    plt.ylabel("Number of observations")
    save_figure(filename)


def plot_scatter(x, y, x_label, y_label, filename):
    """Plot two numerical features together and save the figure."""
    plt.figure()
    plt.scatter(x, y, s=15, alpha=0.5)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    save_figure(filename)


def plot_entropy(bin_numbers, entropies, feature, filename):
    """Plot histogram entropy against the number of bins."""
    plt.figure()
    plt.plot(bin_numbers, entropies, marker="o")
    plt.xlabel("Number of bins")
    plt.ylabel("Entropy (bits)")
    plt.title(feature)
    save_figure(filename)
