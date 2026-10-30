
# MOD550 – Assignment 2: Bayesian Thinking and Classification

## Task 1 – Synthetic Data

### Dataset description

The dataset represents synthetic sensor measurements from an electric motor under normal and abnormal operating conditions.

The dataset contains 1,200 observations, generated using a fixed random seed of 12.

| Variable | Description |
|---|---|
| `f1` | Numerical sensor feature with class-dependent Gaussian distributions |
| `f2` | Numerical sensor feature with unimodal and bimodal distributions |
| `f3` | Numerical sensor feature with a symmetric distribution |
| `f4` | Numerical sensor feature with a class-dependent relationship to f3 |
| `cat` | Categorical operating profile (A, B, C, D) |
| `y` | Target class: 0 = Normal, 1 = Abnormal |

### Dataset generation parameters

| Parameter | Class 0 – Normal | Class 1 – Abnormal |
|---|---|---|
| Observations | 900 | 300 |
| Class proportion | 75% | 25% |
| f1 distribution | Normal(50, 6²) | Normal(57, 6²) |
| f2 distribution | Normal(0, 1²) | 50/50 mixture of Normal(-4, 1²) and Normal(4, 1²) |
| f3 distribution | Standard normal | Standard normal |
| f4 marginal distribution | Standard normal | Standard normal |
| f3 and f4 matching signs | 10% probability | 90% probability |
| Category A | 40% probability | 3 observations assigned |
| Category B | 30% probability | 15% before assigning A |
| Category C | 20% probability | 35% before assigning A |
| Category D | 10% probability | 50% before assigning A |

**Generation settings:**

- Random seed: `12`
- Total observations: `1200`
- Numerical features: `f1`, `f2`, `f3`, `f4`
- Categorical feature: `cat` (A, B, C, D)
- Target variable: `y` (0 = Normal, 1 = Abnormal)
- Generated dataset: [motor_data.csv](data/motor_data.csv)

### Class balance

| Class | Count | Percentage |
|---|---:|---:|
| Normal (0) | 900 | 75% |
| Abnormal (1) | 300 | 25% |

### Category counts by class

| Category | Normal (0) | Abnormal (1) |
|---|---:|---:|
| A | 380 | 3 |
| B | 260 | 33 |
| C | 173 | 109 |
| D | 87 | 155 |

### Figures

#### Figure 1 – Feature distributions (f1 and f2)

![Feature distributions](figures/f1_f2_distributions.png)

*Figure 1: Class-conditional distributions of numerical features f1 and f2.*

The different means (50 and 57) produce overlapping Gaussian distributions for f1. For f2, class 0 has a single peak around zero, while class 1 has two distinct peaks around -4 and +4, resulting from a mixture of two Gaussian distributions.

#### Figure 2 – Relationship between f3 and f4

![Feature relationship](figures/f3_f4_scatter.png)

*Figure 2: Scatter plot of f3 versus f4, coloured by class.*

The two features usually have opposite signs in class 0 and matching signs in class 1. This produces distinct patterns in the scatter plot, while the introduced randomness creates some overlap between the classes.

#### Figure 3 – Marginal distributions (f3 and f4)

![Marginal distributions](figures/f3_f4_marginals.png)

*Figure 3: Class-conditional marginal distributions of f3 and f4.*

Both features follow the same symmetric marginal distributions in each class, resulting in similar histograms. However, the relationship between f3 and f4 differs depending on the class.

#### Figure 4 – Category counts

![Category counts](figures/category_counts.png)

*Figure 4: Observed category frequencies for each class.*

The category frequencies are generated using different class-dependent probabilities. Category A is common in class 0 but appears only three times in class 1, while category D is the most frequent category in class 1.

---

## Task 2 – Beta-binomial Model

## Task 3 – Naive Bayes

## Task 4 – Compare Naive Bayes and a Tree Method

