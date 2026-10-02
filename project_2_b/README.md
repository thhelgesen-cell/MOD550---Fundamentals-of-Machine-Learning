# Project 2B - Real data

## Task 11: Data repository

For Part B, I selected the **Gas Turbine CO and NOx Emission Data Set**
from the UCI Machine Learning Repository.

Repository:  
UCI Machine Learning Repository

Dataset:  
Gas Turbine CO and NOx Emission Data Set

Direct link:  
https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set

DOI:  
https://doi.org/10.24432/C5WC95

The dataset contains 36,733 observations collected from a gas turbine in
Turkey between 2011 and 2015. It contains environmental measurements,
operating measurements, turbine energy yield and emission measurements.

The data are openly available under the Creative Commons Attribution 4.0
International license (CC BY 4.0).

Required citation:

Gas Turbine CO and NOx Emission Data Set [Dataset]. (2019).  
UCI Machine Learning Repository.  
https://doi.org/10.24432/C5WC95

### API access

The dataset is accessed using the official UCI Python client `ucimlrepo`.

The dataset ID used in the API request is:

`551`

The data are therefore downloaded programmatically rather than manually from
the web page.

### Representative features

| Feature | Unit | Data type | Expected range | Meaning |
|---|---|---|---|---|
| AT | °C | Continuous | approximately -6.23 to 37.10 | Ambient temperature |
| GTEP | mbar | Continuous | approximately 17.70 to 40.72 | Gas turbine exhaust pressure |
| TEY | MWh | Continuous | approximately 100.02 to 179.50 | Turbine energy yield |

UCI reports no missing values in the dataset and does not specify a separate
special code for invalid values.

The metadata are detailed enough to identify the measurements, units, ranges,
license and data source. I therefore consider the dataset suitable for the
analysis. One limitation discovered during the integrity check was that some
min/max values in the metadata are rounded compared with the higher precision
values in the raw data.

### Regression question

The numerical regression target is:

**TEY - Turbine Energy Yield [MWh]**

The question is:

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

These variables are measurements that can be available from the turbine and
its surroundings at the time the estimate is made. The regression is therefore
an estimate based on measurements from the same observation, not a forecast of
future turbine output.

### Clustering question

The clustering question is:

**Do the turbine operating measurements contain natural groups that could
represent different operating regimes?**

There are no known true cluster labels. The usefulness of the clustering will
therefore be assessed using silhouette score, cluster sizes, visual inspection
and whether the resulting groups can be interpreted as reasonable operating
patterns.


## Task 12: Real-data analysis

### Data retrieval and reuse of Part A tools

The downloaded dataset contained:

- 36,733 observations
- 12 columns

The tools developed in Part A were imported directly from `project_2_a` and
reused unchanged on the real dataset.

### Integrity check

The integrity check found **7 duplicate observations**.

No missing numerical values were found. After allowing for the slightly higher
precision of the raw values compared with the rounded metadata ranges, no
values were outside the expected ranges.

This differs from the generated dataset in Part A, where the data were designed
to satisfy the assumptions unless they were deliberately corrupted during
testing.

### Distribution statistics, entropy and distribution shape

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

The real distributions show considerably more variation in shape than the
generated data.

AT is almost symmetric, with a skewness of -0.044. CO is strongly
right-skewed, with a skewness of 4.838, while TAT is strongly left-skewed with
a skewness of -1.756.

Some distributions also show structure that is not well described by a single
Gaussian shape. This can indicate multiple operating conditions or overlapping
sub-populations, although the histograms alone are not enough to prove that the
data are truly multi-modal.

![CO histogram](figures/CO_histogram.png)

![TAT histogram](figures/TAT_histogram.png)

Entropy also varies between the features. AH had the highest entropy of the
analysed features at 4.133 bits, while CO had the lowest at 1.793 bits.

Within this binning, higher entropy means that observations are spread more
widely across the available bins, while lower entropy means that more of the
probability is concentrated in fewer bins. This can indicate how much variation
a feature contains, but it does not by itself show whether the feature is useful
for clustering or prediction.

Entropy depends on the chosen histogram bins, so these values describe the
distributions using the chosen binning and should not be interpreted as a
direct ranking of physical importance.

### KL divergence

Two standardized real distributions were compared in both directions:

| Comparison | KL divergence [bits] |
|---|---:|
| AT -> AP | 0.095 |
| AP -> AT | 0.360 |

The two values are different, showing again that KL divergence is asymmetric.

Each numerical feature was also compared with a standardized Gaussian
distribution:

| Feature | KL divergence from Gaussian [bits] |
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

AP was closest to the Gaussian comparison, while TAT differed the most.

The results also show that skewness alone does not describe the complete shape
of a distribution. For example, TEY has low skewness but still has a noticeably
larger KL divergence from the Gaussian comparison than AT or AP.

### Clustering

For the sensible clustering experiment, GTEP, TIT and CDP were used as
operating features. The features were standardized before clustering.

| Method | Cluster sizes | Silhouette score |
|---|---|---:|
| KMeans | 18,575 / 9,513 / 8,645 | 0.668 |
| Gaussian Mixture Model | 20,563 / 7,549 / 8,621 | 0.628 |

Neither method produced noise points.

![KMeans clustering](figures/real_kmeans_clusters.png)

Both methods found structure in the selected operating measurements. However,
there are no known true operating-mode labels in the dataset. The silhouette
scores therefore describe separation between the groups but cannot prove that
the clusters correspond to physically real operating regimes.

#### Deliberately bad clustering

For the deliberately bad clustering experiment, AT and AP were used without
standardization and AP was multiplied by 1000. This deliberately makes one
feature dominate the distance calculation.

The resulting silhouette score was still **0.534**.

![Deliberately bad clustering](figures/real_bad_clustering.png)

This is an important result because the deliberately poor representation still
produces an apparently reasonable internal clustering score. A silhouette score
alone therefore cannot establish whether the clusters are scientifically
meaningful.

### Linear regression

The regression target was turbine energy yield, TEY [MWh].

The useful regression model used AT, AP, AH, AFDP, GTEP, TIT, TAT and CDP as
predictors.

#### Validation results

| Model | MAE [MWh] | RMSE [MWh] | R-squared |
|---|---:|---:|---:|
| Linear regression | 0.762 | 0.974 | 0.996 |
| Training-mean baseline | 11.388 | 15.445 | -0.000 |
| Deliberately bad regression | 11.379 | 15.447 | -0.000 |

#### Final held-out test results

| Model | MAE [MWh] | RMSE [MWh] | R-squared |
|---|---:|---:|---:|
| Linear regression | 0.768 | 0.982 | 0.996 |
| Training-mean baseline | 11.605 | 15.682 | -0.000 |
| Deliberately bad regression | 11.598 | 15.684 | -0.000 |

![Observed and predicted TEY](figures/real_regression_observed_vs_predicted.png)

The useful linear regression performed much better than the training-mean
baseline and retained almost the same performance on the held-out test set.

#### Deliberately bad regression

The deliberately bad regression used only `year` as predictor. Its performance
was almost identical to the baseline.

![Deliberately bad regression](figures/real_bad_regression_observed_vs_predicted.png)

This shows that a regression model can run correctly and still contain almost
no useful predictive information.

### Generated data compared with real data

The real dataset contained effects that were not present in the generated data.

Seven duplicate observations were found. The real distributions also showed
more varied shapes, including strongly skewed features such as CO and TAT.
Another small difference was that the published metadata ranges were rounded
compared with the precision of the raw observations.

#### What surprised me

What surprised me most was that a real dataset with more than 36,000
observations still contained duplicate observations, and that the deliberately
bad clustering could obtain a reasonably high silhouette score despite being
constructed in a scientifically poor way.

In Part A, the data were generated specifically for the analysis, so the
assumptions and relationships were known in advance. The real dataset contained
more irregularities and a wider variety of distribution shapes than the
generated dataset.

#### What cannot be checked with real data

In Part A, the true groups and generating relationships were known because the
data were created deliberately. This made it possible to compare clustering
against known labels and regression against a known relationship.

For the real data, the true groups and generating relationship are unknown.
Silhouette scores and plots can show whether clustering produces separated
groups, but cannot prove that the groups represent real physical operating
states.

Regression performance on held-out data can show predictive usefulness, but it
cannot prove that the fitted model represents the true physical relationship
that generated the measurements.