from data_tools import generate_dataset, check_data
from stats_tools import (
    calculate_pdf, calculate_cdf, calculate_average,
    calculate_std, calculate_skewness, calculate_entropy
)
from plot_tools import (
    plot_pdf, plot_cdf, plot_categories, plot_scatter, plot_entropy
)


def main():
    """Generate pump data, check it and describe its distributions."""
    dataset = generate_dataset()
    report = check_data(dataset)

    if not all(report.values()):
        print("Data integrity check failed.")
        return

    units = {
        "Flow rate": "m³/h",
        "Vibration": "mm/s",
        "Suction pressure": "bar",
        "Discharge pressure": "bar",
        "Bearing temperature": "°C"
    }
    bins = 20

    print(f"{'Feature':<24} {'Unit':<8} {'Average':>10} {'Std':>10} "
          f"{'Skewness':>10} {'Entropy (bits)':>15}")

    for feature, unit in units.items():
        values = dataset[feature]
        average = calculate_average(values)
        std = calculate_std(values)
        skewness = calculate_skewness(values)
        entropy = calculate_entropy(values, bins)

        print(f"{feature:<24} {unit:<8} {average:>10.3f} {std:>10.3f} "
              f"{skewness:>10.3f} {entropy:>15.3f}")

        pdf, edges = calculate_pdf(values, bins)
        cdf, edges = calculate_cdf(values, bins)
        name = feature.lower().replace(" ", "_")
        plot_pdf(pdf, edges, feature, unit, name + "_pdf.png")
        plot_cdf(cdf, edges, feature, unit, name + "_cdf.png")

    plot_categories(dataset["Operating mode"], "Operating mode",
                    "operating_mode_frequency.png")
    plot_scatter(dataset["Flow rate"], dataset["Discharge pressure"],
                 "Flow rate (m³/h)", "Discharge pressure (bar)",
                 "flow_rate_discharge_pressure.png")

    bin_numbers = list(range(5, 101, 5))
    entropies = []
    for number in bin_numbers:
        entropies.append(calculate_entropy(dataset["Vibration"], number))

    plot_entropy(bin_numbers, entropies, "Vibration",
                 "vibration_entropy_bins.png")


if __name__ == "__main__":
    main()
