"""Tools for clustering and model evaluation."""

import numpy as np

from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# Task 8: Clustering


def scale_features(data):
    """Standardize features to mean 0 and standard deviation 1."""
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)

    return scaled_data, scaler


def evaluate_clustering(data, labels):
    """Calculate cluster sizes, noise points and silhouette score."""
    unique_labels, counts = np.unique(
        labels,
        return_counts=True
    )

    cluster_sizes = {}

    for label, count in zip(unique_labels, counts):
        cluster_sizes[int(label)] = int(count)

    noise_points = int(np.sum(labels == -1))

    number_of_clusters = len(unique_labels)

    if -1 in unique_labels:
        number_of_clusters -= 1

    if number_of_clusters < 2:
        silhouette = None

    elif number_of_clusters >= len(data):
        silhouette = None

    else:
        silhouette = silhouette_score(
            data,
            labels
        )

    results = {
        "cluster_sizes": cluster_sizes,
        "noise_points": noise_points,
        "silhouette_score": silhouette,
    }

    return results


def run_kmeans(data, n_clusters=3, random_state=12):
    """Fit k-means and return model, labels and evaluation results."""
    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
    )

    labels = model.fit_predict(data)

    results = evaluate_clustering(
        data,
        labels
    )

    return model, labels, results


def run_gmm(data, n_clusters=3, random_state=12):
    """Fit a Gaussian mixture model and return model, labels and results."""
    model = GaussianMixture(
        n_components=n_clusters,
        covariance_type="full",
        random_state=random_state,
    )

    labels = model.fit_predict(data)

    results = evaluate_clustering(
        data,
        labels
    )

    return model, labels, results


def compare_with_known_groups(labels, known_groups):
    """Compare cluster labels with the known generated groups."""
    return adjusted_rand_score(
        known_groups,
        labels
    )

# Task 9: Linear regression


def split_regression_data(
        data,
        target,
        random_state=12):
    """Split regression data into training, validation and test sets."""
    data_temp, data_test, target_temp, target_test = train_test_split(
        data,
        target,
        test_size=0.20,
        random_state=random_state,
    )

    data_train, data_validation, target_train, target_validation = (
        train_test_split(
            data_temp,
            target_temp,
            test_size=0.25,
            random_state=random_state,
        )
    )

    return (
        data_train,
        data_validation,
        data_test,
        target_train,
        target_validation,
        target_test,
    )


def fit_linear_regression(x_train, y_train):
    """Fit and return an ordinary least-squares linear regression model."""
    model = LinearRegression()

    model.fit(
        x_train,
        y_train
    )

    return model


def predict_linear_regression(model, x):
    """Predict target values using a fitted linear regression model."""
    predictions = model.predict(x)

    return predictions


def evaluate_regression(y_true, y_predicted):
    """Calculate MAE, RMSE and R-squared for regression predictions."""
    mae = mean_absolute_error(
        y_true,
        y_predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_predicted
        )
    )

    if len(y_true) < 2:
        r_squared = None
    else:
        r_squared = r2_score(
            y_true,
            y_predicted
        )

    results = {
        "mae": mae,
        "rmse": rmse,
        "r_squared": r_squared,
    }

    return results


def baseline_predictions(y_train, number_of_predictions):
    """Predict the training-target mean for every observation."""
    training_mean = np.mean(y_train)

    predictions = np.full(
        number_of_predictions,
        training_mean
    )

    return predictions
