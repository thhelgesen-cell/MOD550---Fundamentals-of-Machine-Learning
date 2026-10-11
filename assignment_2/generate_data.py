
import numpy as np
import pandas as pd


def generate_dataset(n=1200, seed=12):
    """Generate synthetic electric motor condition data."""
    rng = np.random.default_rng(seed)

    # 25% abnormal operation, 75% normal operation
    n_abnormal = n // 4
    n_normal = n - n_abnormal

    y = np.array([0] * n_normal + [1] * n_abnormal)
    rng.shuffle(y)

    return y


if __name__ == "__main__":
    dataset = generate_dataset()
    print("Total observations:", len(dataset))
    print("Normal:", np.sum(dataset == 0))
    print("Abnormal:", np.sum(dataset == 1))

