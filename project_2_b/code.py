"""Run the real-data analysis workflow."""

from pathlib import Path
import os
import sys

import numpy as np

from data_tools import download_data


project_b = Path(__file__).resolve().parent
project_root = project_b.parent

sys.path.insert(0, str(project_root))
os.chdir(project_b)


from project_2_a.data_tools import check_data

from project_2_a.stats_tools import (
    calculate_mean,
    calculate_std,
    calculate_skewness,
    calculate_pdf,
    calculate_cdf,
    calculate_entropy,
    calculate_kl_divergence,
    standardize,
    histogram_probabilities,
    gaussian_probabilities,
)

from project_2_a.plot_tools import (
    plot_histogram,
    plot_pdf,
    plot_cdf,
    plot_categories,
    plot_scatter,
    plot_entropy,
    plot_clusters,
)

from project_2_a.model_tools import (
    scale_features,
    run_kmeans,
    run_gmm,
    split_regression_data,
    fit_linear_regression,
    predict_linear_regression,
    evaluate_regression,
    baseline_predictions,
)


# Task 12: Download real-world data

data = download_data()

print(data.head())
print(data.shape)


# Task 12: Integrity check

expected_columns = [
    "year", "AT", "AP", "AH", "AFDP", "GTEP",
    "TIT", "TAT", "TEY", "CDP", "CO", "NOX"
]

valid_ranges = {
    "year": (2011, 2015),
    "AT": (-6.24, 37.11),
    "AP": (985.85, 1036.60),
    "AH": (24.08, 100.20),
    "AFDP": (2.08, 7.62),
    "GTEP": (17.69, 40.72),
    "TIT": (1000.8, 1100.9),
    "TAT": (511.04, 550.61),
    "TEY": (100.02, 179.50),
    "CDP": (9.85, 15.16),
    "CO": (0.0, 44.11),
    "NOX": (25.90, 119.91)
}

report = check_data(
    data,
    expected_columns,
    valid_ranges
)

print(report)

duplicate_count = data.duplicated().sum()

print(
    f"Number of duplicate observations: "
    f"{duplicate_count}"
)


# Task 12: Distribution statistics

features = {
    "AT": ("Ambient temperature", "°C"),
    "AP": ("Ambient pressure", "mbar"),
    "AH": ("Ambient humidity", "%"),
    "AFDP": ("Air filter differential pressure", "mbar"),
    "GTEP": ("Gas turbine exhaust pressure", "mbar"),
    "TIT": ("Turbine inlet temperature", "°C"),
    "TAT": ("Turbine after temperature", "°C"),
    "TEY": ("Turbine energy yield", "MWh"),
    "CDP": ("Compressor discharge pressure", "mbar"),
    "CO": ("Carbon monoxide", "mg/m³"),
    "NOX": ("Nitrogen oxides", "mg/m³")
}

statistics = []

for column, (feature_name, unit) in features.items():
    values = data[column].to_numpy()

    mean = calculate_mean(values)
    std = calculate_std(values)
    skewness = calculate_skewness(values)
    entropy = calculate_entropy(values, bins=25)

    pdf, pdf_edges = calculate_pdf(
        values,
        bins=25
    )

    cdf, cdf_edges = calculate_cdf(
        values,
        bins=25
    )

    statistics.append([
        column,
        mean,
        std,
        skewness,
        entropy
    ])

    plot_histogram(
        values,
        feature_name,
        unit,
        f"{column}_histogram.png",
        bins=25
    )

    plot_pdf(
        pdf,
        pdf_edges,
        feature_name,
        unit,
        f"{column}_pdf.png"
    )

    plot_cdf(
        cdf,
        cdf_edges,
        feature_name,
        unit,
        f"{column}_cdf.png"
    )


print("\nDistribution statistics")

print(
    f"{'Feature':<10}"
    f"{'Mean':>12}"
    f"{'Std':>12}"
    f"{'Skewness':>12}"
    f"{'Entropy':>12}"
)

for row in statistics:
    print(
        f"{row[0]:<10}"
        f"{row[1]:>12.3f}"
        f"{row[2]:>12.3f}"
        f"{row[3]:>12.3f}"
        f"{row[4]:>12.3f}"
    )


# Year is treated as a discrete time variable

plot_categories(
    data["year"].to_numpy(),
    "Year",
    "year_frequency.png"
)


# Task 12: Two-dimensional plot

plot_scatter(
    data["GTEP"].to_numpy(),
    data["TEY"].to_numpy(),
    "Gas turbine exhaust pressure [mbar]",
    "Turbine energy yield [MWh]",
    "GTEP_vs_TEY.png"
)


# Task 12: Entropy as a function of number of bins

bin_numbers = list(range(5, 51, 5))
entropy_values = []

for bins in bin_numbers:
    entropy_values.append(
        calculate_entropy(
            data["AT"].to_numpy(),
            bins=bins
        )
    )

plot_entropy(
    bin_numbers,
    entropy_values,
    "Ambient temperature",
    "AT_entropy_bins.png"
)


# Task 12: KL divergence between two real distributions

at_standardized = standardize(
    data["AT"].to_numpy()
)

ap_standardized = standardize(
    data["AP"].to_numpy()
)

minimum = min(
    np.min(at_standardized),
    np.min(ap_standardized)
)

maximum = max(
    np.max(at_standardized),
    np.max(ap_standardized)
)

common_edges = np.linspace(
    minimum,
    maximum,
    26
)

at_probabilities = histogram_probabilities(
    at_standardized,
    common_edges
)

ap_probabilities = histogram_probabilities(
    ap_standardized,
    common_edges
)

kl_at_ap = calculate_kl_divergence(
    at_probabilities,
    ap_probabilities
)

kl_ap_at = calculate_kl_divergence(
    ap_probabilities,
    at_probabilities
)

print("\nKL divergence between real distributions")
print(f"AT -> AP: {kl_at_ap:.3f} bits")
print(f"AP -> AT: {kl_ap_at:.3f} bits")


# Task 12: KL divergence from Gaussian distributions

kl_results = []

for column in features:
    values = data[column].to_numpy()

    standardized_values = standardize(values)

    _, bin_edges = np.histogram(
        standardized_values,
        bins=25
    )

    data_probabilities = histogram_probabilities(
        standardized_values,
        bin_edges
    )

    gaussian_probability_values = gaussian_probabilities(
        bin_edges,
        mean=0,
        std=1
    )

    kl_divergence = calculate_kl_divergence(
        data_probabilities,
        gaussian_probability_values
    )

    kl_results.append([
        column,
        kl_divergence
    ])


print("\nKL divergence from a Gaussian distribution")

print(
    f"{'Feature':<10}"
    f"{'KL divergence [bits]':>22}"
)

for row in kl_results:
    print(
        f"{row[0]:<10}"
        f"{row[1]:>22.3f}"
    )


# Task 12: Sensible clustering

clustering_features = data[
    ["GTEP", "TIT", "CDP"]
].to_numpy()

scaled_clustering_features, _ = scale_features(
    clustering_features
)

_, kmeans_labels, kmeans_results = run_kmeans(
    scaled_clustering_features,
    n_clusters=3
)

_, gmm_labels, gmm_results = run_gmm(
    scaled_clustering_features,
    n_clusters=3
)

print("\nClustering results")

print("KMeans")
print(
    f"Cluster sizes: "
    f"{kmeans_results['cluster_sizes']}"
)
print(
    f"Noise points: "
    f"{kmeans_results['noise_points']}"
)
print(
    f"Silhouette score: "
    f"{kmeans_results['silhouette_score']:.3f}"
)

print("\nGMM")
print(
    f"Cluster sizes: "
    f"{gmm_results['cluster_sizes']}"
)
print(
    f"Noise points: "
    f"{gmm_results['noise_points']}"
)
print(
    f"Silhouette score: "
    f"{gmm_results['silhouette_score']:.3f}"
)

plot_clusters(
    data["GTEP"].to_numpy(),
    data["CDP"].to_numpy(),
    kmeans_labels,
    "Gas turbine exhaust pressure [mbar]",
    "Compressor discharge pressure [mbar]",
    "KMeans clustering",
    "real_kmeans_clusters.png"
)

plot_clusters(
    data["GTEP"].to_numpy(),
    data["CDP"].to_numpy(),
    gmm_labels,
    "Gas turbine exhaust pressure [mbar]",
    "Compressor discharge pressure [mbar]",
    "GMM clustering",
    "real_gmm_clusters.png"
)


# Task 12: Deliberately bad clustering

bad_clustering_features = np.column_stack([
    data["AT"].to_numpy(),
    data["AP"].to_numpy() * 1000
])

_, bad_kmeans_labels, bad_kmeans_results = run_kmeans(
    bad_clustering_features,
    n_clusters=3
)

print("\nDeliberately bad clustering")
print(
    f"Cluster sizes: "
    f"{bad_kmeans_results['cluster_sizes']}"
)
print(
    f"Silhouette score: "
    f"{bad_kmeans_results['silhouette_score']:.3f}"
)

plot_clusters(
    data["AT"].to_numpy(),
    data["AP"].to_numpy(),
    bad_kmeans_labels,
    "Ambient temperature [°C]",
    "Ambient pressure [mbar]",
    "Deliberately bad clustering",
    "real_bad_clustering.png"
)


# Task 12: Linear regression

regression_features = [
    "AT",
    "AP",
    "AH",
    "AFDP",
    "GTEP",
    "TIT",
    "TAT",
    "CDP"
]

regression_data = data[
    regression_features
].to_numpy()

target = data["TEY"].to_numpy()

(
    data_train,
    data_validation,
    data_test,
    target_train,
    target_validation,
    target_test
) = split_regression_data(
    regression_data,
    target
)

regression_model = fit_linear_regression(
    data_train,
    target_train
)

validation_predictions = predict_linear_regression(
    regression_model,
    data_validation
)

validation_results = evaluate_regression(
    target_validation,
    validation_predictions
)

baseline_validation_predictions = baseline_predictions(
    target_train,
    len(target_validation)
)

baseline_validation_results = evaluate_regression(
    target_validation,
    baseline_validation_predictions
)

print("\nRegression validation results")

print("Linear regression")
print(
    f"MAE: "
    f"{validation_results['mae']:.3f}"
)
print(
    f"RMSE: "
    f"{validation_results['rmse']:.3f}"
)
print(
    f"R-squared: "
    f"{validation_results['r_squared']:.3f}"
)

print("\nTraining-mean baseline")
print(
    f"MAE: "
    f"{baseline_validation_results['mae']:.3f}"
)
print(
    f"RMSE: "
    f"{baseline_validation_results['rmse']:.3f}"
)
print(
    f"R-squared: "
    f"{baseline_validation_results['r_squared']:.3f}"
)

print("\nRegression coefficients")

for feature, coefficient in zip(
        regression_features,
        regression_model.coef_
):
    print(
        f"{feature}: "
        f"{coefficient:.4f}"
    )

print(
    f"Intercept: "
    f"{regression_model.intercept_:.4f}"
)


# Task 12: Deliberately bad regression

bad_regression_data = data[
    ["year"]
].to_numpy()

(
    bad_data_train,
    bad_data_validation,
    bad_data_test,
    bad_target_train,
    bad_target_validation,
    bad_target_test
) = split_regression_data(
    bad_regression_data,
    target
)

bad_regression_model = fit_linear_regression(
    bad_data_train,
    bad_target_train
)

bad_validation_predictions = predict_linear_regression(
    bad_regression_model,
    bad_data_validation
)

bad_validation_results = evaluate_regression(
    bad_target_validation,
    bad_validation_predictions
)

print("\nDeliberately bad regression validation results")

print(
    f"MAE: "
    f"{bad_validation_results['mae']:.3f}"
)
print(
    f"RMSE: "
    f"{bad_validation_results['rmse']:.3f}"
)
print(
    f"R-squared: "
    f"{bad_validation_results['r_squared']:.3f}"
)


# Task 12: Final held-out test evaluation

test_predictions = predict_linear_regression(
    regression_model,
    data_test
)

test_results = evaluate_regression(
    target_test,
    test_predictions
)

baseline_test_predictions = baseline_predictions(
    target_train,
    len(target_test)
)

baseline_test_results = evaluate_regression(
    target_test,
    baseline_test_predictions
)

bad_test_predictions = predict_linear_regression(
    bad_regression_model,
    bad_data_test
)

bad_test_results = evaluate_regression(
    bad_target_test,
    bad_test_predictions
)

print("\nFinal test results")

print("Linear regression")
print(
    f"MAE: "
    f"{test_results['mae']:.3f}"
)
print(
    f"RMSE: "
    f"{test_results['rmse']:.3f}"
)
print(
    f"R-squared: "
    f"{test_results['r_squared']:.3f}"
)

print("\nTraining-mean baseline")
print(
    f"MAE: "
    f"{baseline_test_results['mae']:.3f}"
)
print(
    f"RMSE: "
    f"{baseline_test_results['rmse']:.3f}"
)
print(
    f"R-squared: "
    f"{baseline_test_results['r_squared']:.3f}"
)

print("\nDeliberately bad regression")
print(
    f"MAE: "
    f"{bad_test_results['mae']:.3f}"
)
print(
    f"RMSE: "
    f"{bad_test_results['rmse']:.3f}"
)
print(
    f"R-squared: "
    f"{bad_test_results['r_squared']:.3f}"
)


# Task 12: Regression plots

plot_scatter(
    target_test,
    test_predictions,
    "Observed TEY [MWh]",
    "Predicted TEY [MWh]",
    "real_regression_observed_vs_predicted.png"
)

residuals = target_test - test_predictions

plot_scatter(
    test_predictions,
    residuals,
    "Predicted TEY [MWh]",
    "Residual [MWh]",
    "real_regression_residuals.png"
)

plot_scatter(
    bad_target_test,
    bad_test_predictions,
    "Observed TEY [MWh]",
    "Predicted TEY [MWh]",
    "real_bad_regression_observed_vs_predicted.png"
)

bad_residuals = bad_target_test - bad_test_predictions

plot_scatter(
    bad_test_predictions,
    bad_residuals,
    "Predicted TEY [MWh]",
    "Residual [MWh]",
    "real_bad_regression_residuals.png"
)
