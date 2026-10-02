"""Tests for the complete workflow."""

import numpy as np

from model_tools import (
    split_regression_data,
    fit_linear_regression,
    predict_linear_regression,
    evaluate_regression,
)


# Task 10: Generic workflow validation tests

def test_regression_workflow():
    """Test regression workflow using a known linear relationship."""
    data = np.arange(20, dtype=float).reshape(-1, 1)
    target = 2 * data[:, 0] + 1

    data_train, _, data_test, target_train, _, target_test = (
        split_regression_data(data, target)
    )

    model = fit_linear_regression(data_train, target_train)

    predictions = predict_linear_regression(
        model,
        data_test,
    )

    results = evaluate_regression(
        target_test,
        predictions,
    )

    assert np.isclose(model.coef_[0], 2.0)
    assert np.isclose(model.intercept_, 1.0)
    assert np.isclose(results["mae"], 0.0)
    assert np.isclose(results["rmse"], 0.0)
    assert np.isclose(results["r_squared"], 1.0)


def test_no_regression_data_leakage():
    """Check that changing test targets does not change the fitted model."""
    data = np.arange(30, dtype=float).reshape(-1, 1)
    target = 3 * data[:, 0] + 5

    data_train, _, data_test, target_train, _, _ = (
        split_regression_data(data, target)
    )

    first_model = fit_linear_regression(
        data_train,
        target_train,
    )

    changed_target = target.copy()

    test_indices = data_test[:, 0].astype(int)
    changed_target[test_indices] += 1000

    changed_data_train, _, _, changed_target_train, _, _ = (
        split_regression_data(
            data,
            changed_target,
        )
    )

    second_model = fit_linear_regression(
        changed_data_train,
        changed_target_train,
    )

    assert np.allclose(data_train, changed_data_train)
    assert np.allclose(target_train, changed_target_train)
    assert np.isclose(
        first_model.coef_[0],
        second_model.coef_[0]
    )
    assert np.isclose(
        first_model.intercept_,
        second_model.intercept_
    )
