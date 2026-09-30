"""Run the statistical analysis and plotting."""

import numpy as np

from data_tools import synthetic_data

from stats_tools import (
    calculate_mean,
    calculate_std,
    calculate_skewness,
    calculate_entropy,
    calculate_pdf,
    calculate_cdf,
    calculate_kl_divergence,
    standardize,
    histogram_probabilities,
    gaussian_probabilities,
)

from plot_tools import (
    plot_histogram,
    plot_categories,
    plot_scatter,
    plot_pdf,
    plot_cdf,
    plot_entropy,
)


def main():
    """Run the statistical analysis and create the plots."""
    dataset = synthetic_data()

    numerical_features = {
        "flow_rate": "m³/h",
        "vibration": "mm/s",
        "suction_pressure": "bar",
        "discharge_pressure": "bar",
        "bearing_temperature": "°C",
    }

    print("Feature statistics")
    print()

    for feature, unit in numerical_features.items():
        values = dataset[feature]

        mean = calculate_mean(values)
        std = calculate_std(values)
        skewness = calculate_skewness(values)
        entropy = calculate_entropy(values)

        print(feature)
        print(f"Mean: {mean:.3f}")
        print(f"Standard deviation: {std:.3f}")
        print(f"Skewness: {skewness:.3f}")
        print(f"Entropy: {entropy:.3f}")
        print()

        plot_histogram(
            values,
            feature,
            unit,
            feature + "_histogram.png"
        )

        pdf, edges = calculate_pdf(values)
        plot_pdf(
            pdf,
            edges,
            feature,
            unit,
            feature + "_pdf.png"
        )

        cdf, edges = calculate_cdf(values)
        plot_cdf(
            cdf,
            edges,
            feature,
            unit,
            feature + "_cdf.png"
        )

    plot_categories(
        dataset["operating_mode"],
        "Operating mode",
        "operating_mode_frequency.png"
    )

    plot_scatter(
        dataset["flow_rate"],
        dataset["discharge_pressure"],
        "Flow rate [m³/h]",
        "Discharge pressure [bar]",
        "flow_rate_vs_discharge_pressure.png"
    )

    bin_numbers = list(range(5, 51, 5))
    entropy_values = []

    for number in bin_numbers:
        entropy_values.append(
            calculate_entropy(
                dataset["vibration"],
                bins=number
            )
        )

    plot_entropy(
        bin_numbers,
        entropy_values,
        "Vibration",
        "vibration_entropy_bins.png"
    )

    # Task 6: KL divergence

    flow_rate = dataset["flow_rate"]
    vibration = dataset["vibration"]

    flow_standardized = standardize(flow_rate)
    vibration_standardized = standardize(vibration)

    minimum = min(
        np.min(flow_standardized),
        np.min(vibration_standardized)
    )

    maximum = max(
        np.max(flow_standardized),
        np.max(vibration_standardized)
    )

    bin_edges = np.linspace(minimum, maximum, 26)

    flow_probabilities = histogram_probabilities(
        flow_standardized,
        bin_edges
    )

    vibration_probabilities = histogram_probabilities(
        vibration_standardized,
        bin_edges
    )

    flow_to_vibration = calculate_kl_divergence(
        flow_probabilities,
        vibration_probabilities
    )

    vibration_to_flow = calculate_kl_divergence(
        vibration_probabilities,
        flow_probabilities
    )

    print("KL divergence")
    print()
    print(f"Flow -> vibration: {flow_to_vibration:.3f} bits")
    print(f"Vibration -> flow: {vibration_to_flow:.3f} bits")
    print()

    print("KL divergence from Gaussian distribution")
    print()

    for feature in numerical_features:
        values = dataset[feature]

        mean = calculate_mean(values)
        std = calculate_std(values)

        _, edges = np.histogram(values, bins=25)

        feature_probabilities = histogram_probabilities(
            values,
            edges
        )

        gaussian = gaussian_probabilities(
            edges,
            mean,
            std
        )

        kl_gaussian = calculate_kl_divergence(
            feature_probabilities,
            gaussian
        )

        print(f"{feature}: {kl_gaussian:.3f} bits")


if __name__ == "__main__":
    main()