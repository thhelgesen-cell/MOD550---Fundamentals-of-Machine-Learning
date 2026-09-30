"""Run the statistical analysis and plotting."""

from data_tools import synthetic_data

from stats_tools import (
    calculate_mean, calculate_std, calculate_skewness,
    calculate_entropy, calculate_pdf, calculate_cdf,
)

from plot_tools import (
    plot_histogram, plot_categories, plot_scatter,
    plot_pdf, plot_cdf, plot_entropy,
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
            calculate_entropy(dataset["vibration"], bins=number)
        )

    plot_entropy(
        bin_numbers,
        entropy_values,
        "Vibration",
        "vibration_entropy_bins.png"
    )


if __name__ == "__main__":
    main()
