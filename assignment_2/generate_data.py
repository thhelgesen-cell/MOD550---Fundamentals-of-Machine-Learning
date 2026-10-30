
"""Generate and explore synthetic motor sensor measurements for MOD550 Task 1."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent


def generate_dataset(n=1200, seed=12):
    """Create sensor readings for normal (0) and abnormal (1) motor states."""
    if not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)) or n < 1000:
        raise ValueError("n must be an integer of at least 1000")
    rng = np.random.default_rng(seed)

    n_abnormal = n // 4
    n_normal = n - n_abnormal
    y = np.array([0] * n_normal + [1] * n_abnormal)
    rng.shuffle(y)

    # f1: a normal distribution in each class, with different means.
    f1 = rng.normal(loc=50 + 7 * y, scale=6, size=n)

    # f2: one mode for class 0, two separated modes for class 1.
    mode = rng.choice([-1, 1], size=n)
    f2 = rng.normal(loc=np.where(y == 1, 4 * mode, 0), scale=1, size=n)

    # f3 and f4: identical N(0,1) marginals within each class.
    # Their signs usually agree in class 1 and disagree in class 0.
    f3 = rng.normal(loc=0, scale=1, size=n)
    same_sign = rng.random(n) < np.where(y == 1, 0.90, 0.10)
    f4 = np.where(same_sign, 1, -1) * np.sign(f3) * np.abs(
        rng.normal(loc=0, scale=1, size=n)
    )

    # cat: four controller profiles. A is common in class 0, rare in class 1.
    cat = np.empty(n, dtype=object)
    cat[y == 0] = rng.choice(list("ABCD"), size=n_normal, p=[0.4, 0.3, 0.2, 0.1])
    cat[y == 1] = rng.choice(list("BCD"), size=n_abnormal, p=[0.15, 0.35, 0.5])
    rare_positions = rng.choice(np.flatnonzero(y == 1), size=3, replace=False)
    cat[rare_positions] = "A"

    return pd.DataFrame({
        "f1": f1,
        "f2": f2,
        "f3": f3,
        "f4": f4,
        "cat": cat,
        "y": y
    })


def check_dataset(data):
    """Check exact requirements and report observed statistical properties."""
    n = len(data)
    class_counts = data["y"].value_counts().reindex([0, 1], fill_value=0)
    category_counts = pd.crosstab(data["cat"], data["y"]).reindex(
        index=list("ABCD"), columns=[0, 1], fill_value=0
    )
    sign_match = data["f3"] * data["f4"] > 0
    sign_rates = sign_match.groupby(data["y"]).mean()

    assert n >= 1000
    assert list(data.columns) == ["f1", "f2", "f3", "f4", "cat", "y"]
    assert data.notna().all().all()
    assert data["y"].isin([0, 1]).all()
    assert 0.15 <= class_counts[1] / n <= 0.35
    assert category_counts.index.size >= 4
    assert category_counts.loc["A", 1] <= 5
    assert category_counts.loc["A", 0] > category_counts.loc["A", 1]
    assert sign_rates[1] > 0.5 and sign_rates[0] < 0.5

    class_summary = pd.DataFrame({
        "count": class_counts,
        "percentage": (100 * class_counts / n).round(2),
    }).rename_axis("y")

    return class_summary, category_counts, sign_rates


def save_plots(data, figure_dir):
    """Save exploratory figures showing each feature's relation to class."""
    figure_dir.mkdir(parents=True, exist_ok=True)

    # Distributions for f1 and f2
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))

    for ax, feature in zip(axs, ["f1", "f2"]):
        for cls in (0, 1):
            subset = data.loc[data["y"] == cls, feature]
            ax.hist(
                subset, bins=35, density=True, alpha=0.5,
                label=f"y = {cls}"
            )
        ax.set_title(f"{feature} by class")
        ax.set_xlabel("Synthetic sensor reading")
        ax.set_ylabel("Density")
        ax.legend()

    fig.tight_layout()
    fig.savefig(figure_dir / "f1_f2_distributions.png", dpi=160)
    plt.close(fig)

    # Joint relationship between f3 and f4
    fig, ax = plt.subplots(figsize=(6, 5))

    for cls in (0, 1):
        subset = data.loc[data["y"] == cls]
        ax.scatter(
            subset["f3"], subset["f4"],
            s=11, alpha=0.35, label=f"y = {cls}"
        )

    ax.axhline(0, linewidth=0.7, color="gray")
    ax.axvline(0, linewidth=0.7, color="gray")
    ax.set(
        xlabel="f3",
        ylabel="f4",
        title="f3 and f4: class-dependent sign relationship"
    )
    ax.legend()

    fig.tight_layout()
    fig.savefig(figure_dir / "f3_f4_scatter.png", dpi=160)
    plt.close(fig)

    # Marginal distributions for f3 and f4
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))

    for ax, feature in zip(axs, ["f3", "f4"]):
        for cls in (0, 1):
            ax.hist(
                data.loc[data["y"] == cls, feature],
                bins=35, density=True, alpha=0.5,
                label=f"y = {cls}"
            )
        ax.set(
            xlabel=feature,
            ylabel="Density",
            title=f"{feature} marginal distribution"
        )
        ax.legend()

    fig.tight_layout()
    fig.savefig(figure_dir / "f3_f4_marginals.png", dpi=160)
    plt.close(fig)

    # Category counts by class
    table = pd.crosstab(data["cat"], data["y"]).reindex(
        index=list("ABCD"), columns=[0, 1], fill_value=0
    )

    fig, ax = plt.subplots(figsize=(7, 4))
    table.plot(kind="bar", ax=ax)

    ax.set(
        xlabel="Controller operating profile (cat)",
        ylabel="Count",
        title="Category counts by class"
    )
    ax.tick_params(axis="x", rotation=0)

    fig.tight_layout()
    fig.savefig(figure_dir / "category_counts.png", dpi=160)
    plt.close(fig)


def main():
    """Generate CSV files, validation summary, and figures."""
    data = generate_dataset(n=1200, seed=12)

    data_dir = BASE_DIR / "data"
    figure_dir = BASE_DIR / "figures"

    data_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(data_dir / "motor_data.csv", index=False)

    class_summary, category_counts, sign_rates = check_dataset(data)

    class_summary.to_csv(data_dir / "class_balance.csv")
    category_counts.to_csv(data_dir / "category_counts.csv")

    save_plots(data, figure_dir)

    print("Class balance:\n", class_summary.to_string())
    print("\nCategory counts by class:\n", category_counts.to_string())
    print("\nSame-sign proportions (f3, f4):\n", sign_rates.to_string())
    print("\nf1 mean by class:\n", data.groupby("y")["f1"].mean().to_string())
    print("\nSaved files to", BASE_DIR)


if __name__ == "__main__":
    main()

