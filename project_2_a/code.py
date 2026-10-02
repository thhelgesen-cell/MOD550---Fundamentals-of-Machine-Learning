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
    plot_clusters,
    plot_observed_vs_predicted,
    plot_residuals,
)

from model_tools import (
    scale_features,
    run_kmeans,
    run_gmm,
    compare_with_known_groups,
    split_regression_data,
    fit_linear_regression,
    predict_linear_regression,
    evaluate_regression,
    baseline_predictions,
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

    # Task 4: Distribution statistics and plots

    statistics = []

    for feature, unit in numerical_features.items():
        values = dataset[feature]

        mean = calculate_mean(values)
        std = calculate_std(values)
        skewness = calculate_skewness(values)
        entropy = calculate_entropy(values)

        statistics.append([
            feature,
            mean,
            std,
            skewness,
            entropy
        ])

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

    print("Feature statistics")
    print()

    print(
        f"{'Feature':<24}"
        f"{'Mean':>12}"
        f"{'Std':>12}"
        f"{'Skewness':>12}"
        f"{'Entropy':>12}"
    )

    for row in statistics:
        print(
            f"{row[0]:<24}"
            f"{row[1]:>12.3f}"
            f"{row[2]:>12.3f}"
            f"{row[3]:>12.3f}"
            f"{row[4]:>12.3f}"
        )

    print()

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

    # Task 5: Entropy and number of bins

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

    # Task 7: KL divergence and triangle inequality

    p = np.array([0.9, 0.1])
    q = np.array([0.5, 0.5])
    r = np.array([0.1, 0.9])

    kl_p_q = calculate_kl_divergence(p, q)
    kl_q_r = calculate_kl_divergence(q, r)
    kl_p_r = calculate_kl_divergence(p, r)

    print()
    print("Task 7: KL triangle inequality")
    print()
    print(f"D_KL(P || Q): {kl_p_q:.3f} bits")
    print(f"D_KL(Q || R): {kl_q_r:.3f} bits")
    print(f"D_KL(P || R): {kl_p_r:.3f} bits")
    print(
        "Triangle inequality satisfied:",
        kl_p_r <= kl_p_q + kl_q_r
    )
    print()

    # Task 8: Clustering

    clustering_data = np.column_stack(
        (
            dataset["flow_rate"],
            dataset["discharge_pressure"],
        )
    )

    scaled_clustering_data, _ = scale_features(
        clustering_data
    )

    _, kmeans_labels, kmeans_results = run_kmeans(
        scaled_clustering_data,
        n_clusters=3,
    )

    _, gmm_labels, gmm_results = run_gmm(
        scaled_clustering_data,
        n_clusters=3,
    )

    kmeans_ari = compare_with_known_groups(
        kmeans_labels,
        dataset["operating_mode"],
    )

    gmm_ari = compare_with_known_groups(
        gmm_labels,
        dataset["operating_mode"],
    )

    print()
    print("Task 8: Clustering")
    print()

    print("K-means")
    print("Cluster sizes:", kmeans_results["cluster_sizes"])
    print(
        "Silhouette score:",
        round(kmeans_results["silhouette_score"], 3)
    )
    print(
        "Adjusted Rand Index:",
        round(kmeans_ari, 3)
    )
    print()

    print("Gaussian Mixture Model")
    print("Cluster sizes:", gmm_results["cluster_sizes"])
    print(
        "Silhouette score:",
        round(gmm_results["silhouette_score"], 3)
    )
    print(
        "Adjusted Rand Index:",
        round(gmm_ari, 3)
    )
    print()

    plot_clusters(
        dataset["flow_rate"],
        dataset["discharge_pressure"],
        kmeans_labels,
        "Flow rate [m³/h]",
        "Discharge pressure [bar]",
        "K-means clustering",
        "kmeans_clusters.png",
    )

    plot_clusters(
        dataset["flow_rate"],
        dataset["discharge_pressure"],
        gmm_labels,
        "Flow rate [m³/h]",
        "Discharge pressure [bar]",
        "GMM clustering",
        "gmm_clusters.png",
    )

    # Task 8: Deliberately bad clustering

    bad_clustering_data = np.column_stack(
        (
            dataset["flow_rate"],
            dataset["suction_pressure"] * 1000,
        )
    )

    _, bad_labels, bad_results = run_kmeans(
        bad_clustering_data,
        n_clusters=3,
    )

    bad_ari = compare_with_known_groups(
        bad_labels,
        dataset["operating_mode"],
    )

    print("Deliberately bad clustering")
    print("Cluster sizes:", bad_results["cluster_sizes"])
    print(
        "Silhouette score:",
        round(bad_results["silhouette_score"], 3)
    )
    print(
        "Adjusted Rand Index:",
        round(bad_ari, 3)
    )

    plot_clusters(
        dataset["flow_rate"],
        dataset["suction_pressure"],
        bad_labels,
        "Flow rate [m³/h]",
        "Suction pressure [bar]",
        "Deliberately bad clustering",
        "bad_clustering.png",
    )

    # Task 9: Linear regression

    regression_data = np.column_stack(
        (
            dataset["flow_rate"],
            dataset["bearing_temperature"],
        )
    )

    target = dataset["discharge_pressure"]

    (
        data_train,
        data_validation,
        data_test,
        target_train,
        target_validation,
        target_test,
    ) = split_regression_data(
        regression_data,
        target,
    )

    # Sensible model:
    # flow rate predicts discharge pressure.

    flow_train = data_train[:, 0].reshape(-1, 1)
    flow_validation = data_validation[:, 0].reshape(-1, 1)
    flow_test = data_test[:, 0].reshape(-1, 1)

    sensible_model = fit_linear_regression(
        flow_train,
        target_train,
    )

    sensible_validation_predictions = predict_linear_regression(
        sensible_model,
        flow_validation,
    )

    sensible_validation_results = evaluate_regression(
        target_validation,
        sensible_validation_predictions,
    )

    # Baseline model:
    # always predicts the mean discharge pressure from the training data.

    baseline_validation_predictions = baseline_predictions(
        target_train,
        len(target_validation),
    )

    baseline_validation_results = evaluate_regression(
        target_validation,
        baseline_validation_predictions,
    )

    # Deliberately wrong model:
    # bearing temperature was generated independently of discharge pressure.

    temperature_train = data_train[:, 1].reshape(-1, 1)
    temperature_validation = data_validation[:, 1].reshape(-1, 1)
    temperature_test = data_test[:, 1].reshape(-1, 1)

    wrong_model = fit_linear_regression(
        temperature_train,
        target_train,
    )

    wrong_validation_predictions = predict_linear_regression(
        wrong_model,
        temperature_validation,
    )

    wrong_validation_results = evaluate_regression(
        target_validation,
        wrong_validation_predictions,
    )

    print()
    print("Task 9: Linear regression")
    print()

    print("Validation results")
    print()

    print("Sensible model")
    print(
        f"Coefficient: {sensible_model.coef_[0]:.4f} "
        "bar per (m³/h)"
    )
    print(
        f"Intercept: {sensible_model.intercept_:.4f} bar"
    )
    print(
        f"MAE: {sensible_validation_results['mae']:.4f} bar"
    )
    print(
        f"RMSE: {sensible_validation_results['rmse']:.4f} bar"
    )
    print(
        f"R-squared: "
        f"{sensible_validation_results['r_squared']:.4f}"
    )
    print()

    print("Baseline")
    print(
        f"MAE: {baseline_validation_results['mae']:.4f} bar"
    )
    print(
        f"RMSE: {baseline_validation_results['rmse']:.4f} bar"
    )
    print(
        f"R-squared: "
        f"{baseline_validation_results['r_squared']:.4f}"
    )
    print()

    print("Deliberately wrong model")
    print(
        f"Coefficient: {wrong_model.coef_[0]:.4f} bar/°C"
    )
    print(
        f"Intercept: {wrong_model.intercept_:.4f} bar"
    )
    print(
        f"MAE: {wrong_validation_results['mae']:.4f} bar"
    )
    print(
        f"RMSE: {wrong_validation_results['rmse']:.4f} bar"
    )
    print(
        f"R-squared: "
        f"{wrong_validation_results['r_squared']:.4f}"
    )
    print()

    # Final test set

    sensible_test_predictions = predict_linear_regression(
        sensible_model,
        flow_test,
    )

    sensible_test_results = evaluate_regression(
        target_test,
        sensible_test_predictions,
    )

    baseline_test_predictions = baseline_predictions(
        target_train,
        len(target_test),
    )

    baseline_test_results = evaluate_regression(
        target_test,
        baseline_test_predictions,
    )

    wrong_test_predictions = predict_linear_regression(
        wrong_model,
        temperature_test,
    )

    wrong_test_results = evaluate_regression(
        target_test,
        wrong_test_predictions,
    )

    print("Final test results")
    print()

    print("Sensible model")
    print(
        f"MAE: {sensible_test_results['mae']:.4f} bar"
    )
    print(
        f"RMSE: {sensible_test_results['rmse']:.4f} bar"
    )
    print(
        f"R-squared: "
        f"{sensible_test_results['r_squared']:.4f}"
    )
    print()

    print("Baseline")
    print(
        f"MAE: {baseline_test_results['mae']:.4f} bar"
    )
    print(
        f"RMSE: {baseline_test_results['rmse']:.4f} bar"
    )
    print(
        f"R-squared: "
        f"{baseline_test_results['r_squared']:.4f}"
    )
    print()

    print("Deliberately wrong model")
    print(
        f"MAE: {wrong_test_results['mae']:.4f} bar"
    )
    print(
        f"RMSE: {wrong_test_results['rmse']:.4f} bar"
    )
    print(
        f"R-squared: "
        f"{wrong_test_results['r_squared']:.4f}"
    )

    plot_observed_vs_predicted(
        target_test,
        sensible_test_predictions,
        "Sensible model: observed vs predicted",
        "sensible_observed_vs_predicted.png",
    )

    plot_residuals(
        sensible_test_predictions,
        target_test,
        "Sensible model: residuals",
        "sensible_residuals.png",
    )

    plot_observed_vs_predicted(
        target_test,
        wrong_test_predictions,
        "Wrong model: observed vs predicted",
        "wrong_observed_vs_predicted.png",
    )

    plot_residuals(
        wrong_test_predictions,
        target_test,
        "Wrong model: residuals",
        "wrong_residuals.png",
    )


if __name__ == "__main__":
    main()
