# Project 2B – Real gas turbine data

## Task 11: Data repository

I selected the [Gas Turbine CO and NOx Emission Data Set](https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set) from the UCI Machine Learning Repository. It contains 36,733 observations from a gas turbine in Turkey, collected between 2011 and 2015.

The license is Creative Commons Attribution 4.0 International (CC BY 4.0). Dataset citation:

Gas Turbine CO and NOx Emission Data Set [Dataset]. (2019). UCI Machine Learning Repository. https://doi.org/10.24432/C5WC95

I used the official Python client `ucimlrepo`, with dataset ID `551`, to retrieve the data programmatically.

### Some representative features

| Feature | Unit | Type | Expected range | Meaning |
|---|---|---|---|---|
| AT | °C | Continuous | About -6.23 to 37.10 | Ambient temperature |
| GTEP | mbar | Continuous | About 17.70 to 40.72 | Gas turbine exhaust pressure |
| TEY | MWh | Continuous | About 100.02 to 179.50 | Turbine energy yield |

UCI reports no missing values and does not define a separate code for invalid values. The metadata are sufficiently clear for this analysis, so I consider the dataset reliable for the intended use. They also states that the dataset can be used for both regression and clustering. 

### Regression target and predictors
The numerical regression target is **TEY - Turbine Energy Yield [MWh]**.

**Can turbine energy yield be estimated from environmental and turbine
operating measurements?**

The predictors used are:

- AT
- AP
- AH
- AFDP
- GTEP
- TIT
- TAT
- CDP

All predictors are measurements available at the time of estimation.

### Clustering

**Do the selected turbine operating measurements form distinct natural groups?**

There are no known correct groups in this dataset. I therefore compare the clustering
methods using the silhouette score and the cluster plots.

## Task 12: Real-data analysis

### Retrieval and integrity

The download contains 36,733 rows and 12 columns, including `year`. The download function saves the data, API metadata and download time locally. If the CSV already exists, it reads that file and prints a message instead of downloading again.

I imported the analysis tools from `project_2_a` and used them unchanged. Year is treated as a discrete time variable and shown in a frequency chart, separately from the 11 numerical measurements below.

The integrity check found **seven duplicate observations** and no missing numerical values. No values were outside the adjusted ranges. The duplicates were retained in the analysis. This differs from the generated data, where such problems were only introduced deliberately in the tests.

### Distributions and entropy

I used 25 bins, as in Part A. The program saves histograms, PDF and CDF plots for the numerical measurements.

| Feature | Mean | Std | Skewness | Entropy [bits] |
|---|---:|---:|---:|---:|
| AT | 17.713 | 7.447 | -0.044 | 4.097 |
| AP | 1013.070 | 6.463 | 0.194 | 3.705 |
| AH | 77.867 | 14.461 | -0.628 | 4.133 |
| AFDP | 3.926 | 0.774 | 0.381 | 3.798 |
| GTEP | 25.564 | 4.196 | 0.329 | 3.882 |
| TIT | 1081.428 | 17.536 | -0.888 | 3.577 |
| TAT | 546.159 | 6.842 | -1.756 | 2.221 |
| TEY | 133.506 | 15.618 | 0.117 | 3.759 |
| CDP | 12.061 | 1.089 | 0.237 | 3.978 |
| CO | 2.372 | 2.263 | 4.838 | 1.793 |
| NOX | 65.293 | 11.678 | 1.027 | 3.577 |

AT (Ambient Temperature), AP (Ambient Pressure), AH (Ambient Humidity),
AFDP (Air Filter Differential Pressure), GTEP (Gas Turbine Exhaust Pressure),
TIT (Turbine Inlet Temperature), TAT (Turbine After Temperature),
TEY (Turbine Energy Yield), CDP (Compressor Discharge Pressure),
CO (Carbon Monoxide) and NOX (Nitrogen Oxides).

AT is almost symmetric, CO is strongly right-skewed and TAT is left-skewed.

![CO histogram](figures/CO_histogram.png)

![TAT histogram](figures/TAT_histogram.png)

AH has the highest entropy, at 4.133 bits, and CO the lowest, at 1.793 bits.
With this binning, AH's probability is more evenly distributed between bins.

Entropy alone does not show whether a feature is useful for clustering or regression.
It also does not directly describe the physical size of the variation.

### KL divergence

After standardizing AT and AP and using common bins, I obtained 0.095 bits for AT → AP and 0.360 bits for AP → AT. The different values show that KL divergence is asymmetric.

| Feature | KL divergence to Gaussian [bits] |
|---|---:|
| AT | 0.049 |
| AP | 0.019 |
| AH | 0.070 |
| AFDP | 0.050 |
| GTEP | 0.311 |
| TIT | 0.377 |
| TAT | 1.498 |
| TEY | 0.562 |
| CDP | 0.396 |
| CO | 0.439 |
| NOX | 0.109 |

AP was closest to the Gaussian comparison and TAT differed most. TEY has low skewness but a relatively high KL value, showing that a roughly symmetric distribution is not necessarily Gaussian. These comparisons use the same histogram and Gaussian approximation as in Part A.

### Clustering

I used standardized GTEP, TIT and CDP because they describe turbine operating conditions. Both methods used three clusters. Because there are no known group labels, three clusters is only an exploratory choice.

| Method | Cluster sizes | Silhouette score |
|---|---|---:|
| K-means | 18,575 / 9,513 / 8,645 | 0.668 |
| GMM | 20,563 / 7,549 / 8,621 | 0.628 |

![Real-data k-means](figures/real_kmeans_clusters.png)

![Real-data GMM](figures/real_gmm_clusters.png)

Neither method identifies noise points. K-means had a higher silhouette score, which means the groups were better separated in the selected feature space.

The plots only show two of the three features used for clustering.

For the bad example, I used AT and AP without standardizing and multiplied AP by 1000. This makes ambient pressure dominate the distance calculation.

![Bad clustering](figures/real_bad_clustering.png)

The silhouette score was still **0.534**, showing that a poor clustering setup can still produce a fairly high internal score.

Without true group labels, the physical meaning of these clusters cannot be verified.

### Linear regression

I used TEY [MWh] as the target and the eight predictors listed in Task 11. The data were split into 60% training, 20% validation and 20% test data.

The baseline predicts the mean of the training target. The deliberately bad model uses only `year` and leaves out the operating measurements.

| Model | Validation MAE [MWh] | Validation RMSE [MWh] | Validation R² |
|---|---:|---:|---:|
| Linear regression | 0.762 | 0.974 | 0.996 |
| Baseline | 11.388 | 15.445 | ≈ 0 |
| Bad regression | 11.379 | 15.447 | ≈ 0 |

| Model | Test MAE [MWh] | Test RMSE [MWh] | Test R² |
|---|---:|---:|---:|
| Linear regression | 0.768 | 0.982 | 0.996 |
| Baseline | 11.605 | 15.682 | ≈ 0 |
| Bad regression | 11.598 | 15.684 | ≈ 0 |

The near-zero R² values above were reported as `-0.000` when rounded to three decimals.

![Regression: test predictions](figures/real_regression_observed_vs_predicted.png)

![Regression: test residuals](figures/real_regression_residuals.png)

![Bad regression: test predictions](figures/real_bad_regression_observed_vs_predicted.png)

![Bad regression: test residuals](figures/real_bad_regression_residuals.png)

The linear regression performs much better than the baseline and gives similar results on the validation and test sets.

The year-only model performs almost the same as the baseline, showing that `year` alone is not useful for predicting TEY.

### What changed with real data?

The real data contained duplicates, rounded metadata ranges and more varied distribution shapes.

One notable result was that the deliberately bad clustering still had a silhouette score of 0.534.

In Part A, I knew the true operating modes and the relationship used to generate the target. With the real data, I do not know the true groups or the exact physical relationship.

The models can therefore be evaluated using scores, plots and held-out data, but these do not prove that the discovered groups or relationships are physically correct.

## AI usage

I used ChatGPT for support during the work on this assignment.

AI was used to discuss and clarify parts of the assignment, explain statistical and
programming concepts, review code I had written, identify possible errors, and discuss
ways to simplify and improve readability and structure. It was also used for language
review and for support with the API/data retrieval workflow in Part B.

Suggestions from AI were reviewed rather than accepted automatically. I ran the code
myself and checked the resulting outputs, figures and numerical results.

During development I regularly used automated testing and code-quality tools that provided
direct feedback on the code:

- `pytest` to run automated tests and identify failing behaviour
- `pylint` to identify code-quality problems and suggest areas for improvement
- `pydocstyle` to identify missing or incorrectly formatted docstrings
- `pycodestyle` to identify PEP 8 style violations

These tools were used repeatedly during development. Their feedback was used to locate
problems and guide corrections, and the programs were rerun after changes to verify that
the outputs, figures and numerical results were still reproduced.

### Additional clarification on AI usage (19 October 2026)

Following the lecturer's recent announcement regarding AI declarations, I would like to clarify my previous statement.

I used ChatGPT as a learning tool and mentor to help me understand parts of the assignment description and what the professor wanted, explain theoretical concepts and syntax controls. I also used it to review and discuss my own code, which I used in combination with the «py» quality tools.
My intention was to learn and understand the concepts, not to have AI select models, perform analyses or write the submitted discussions for me. I made these decisions myself and wrote and tested my submitted code.

My understanding was that this type of learning support was permitted under the official MOD550 course description for autumn 2026, which describes AI as a tool for explaining concepts and reviewing student-written code.

**Reference:** [MOD550 – Official course description, autumn 2026](https://www.uis.no/nb/course/MOD550_1?semester=2026H)
