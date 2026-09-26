# Synthetic pump dataset

The dataset represents 500 simulated observations of a pump under three
operating modes: `low_flow`, `normal_flow` and `high_flow`. These are synthetic
data, not measurements from a real pump. Random seed `12` is used to make the
dataset reproducible.

| Feature | Type | Unit | Generation |
|---|---|---|---|
| Operating mode | Categorical | - | Randomly selected between `low_flow`, `normal_flow` and `high_flow`. Three modes were chosen to give the dataset known groups that can later be compared with clustering results. |
| Flow rate | Numerical | m³/h | Normally distributed around `100` with standard deviation `5`. The operating mode shifts the flow rate by `-8` for `low_flow` and `+8` for `high_flow`. The shift was chosen to make the operating modes different, while still allowing some overlap between them. |
| Vibration | Numerical | mm/s | Lognormally distributed using `mean=1` and `sigma=0.5`. A lognormal distribution was chosen to create a clearly right-skewed feature instead of another symmetric feature. |
| Suction pressure | Numerical | bar | Normally distributed around `3.0` with standard deviation `0.05`. The small standard deviation was chosen to make this the almost constant feature in the dataset. |
| Discharge pressure | Numerical | bar | Depends on flow rate according to `10 - 0.04 * (flow_rate - 100) + ε`, where `ε` is normally distributed noise with mean `0` and standard deviation `0.1` bar. The negative relationship was chosen so discharge pressure decreases when flow increases. The noise makes the relationship less perfect. |
| Bearing temperature | Numerical | °C | Normally distributed around `65` with standard deviation `3`. This gives another numerical pump measurement with normal variation. |

## Relationships in the data

Operating mode affects flow rate and gives the dataset three known groups.
The operating mode labels will not be used as numerical input when clustering
the data later.

Discharge pressure is negatively related to flow rate and is the numerical
target for later regression. Since the generating relationship is known, the
regression result can later be compared with the relationship used to create
the data.

Vibration, suction pressure and bearing temperature are generated independently
of operating mode.

## Task 4: Distributions

I use 20 equally spaced bins for each numerical feature. With 500 observations, this gives enough detail to show the shape of the distributions without making the bins too small.

The probability density function (PDF) is based on the histogram counts and bin widths, and is normalised so that the total area is 1. The cumulative distribution function (CDF) is found by adding the bin probabilities from left to right.

The standard deviation uses division by `N`. Skewness describes how asymmetric a distribution is. For constant data, skewness is undefined and the function returns `NaN`.

Entropy is calculated from the bin probabilities using logarithm base 2, so the result is given in bits. Empty bins are skipped because they have zero probability.

`Operating mode` is categorical, so it is shown as a frequency bar chart instead of using numerical statistics such as mean and standard deviation.

Entropy depends on the chosen number of bins. The vibration entropy is therefore also plotted for different numbers of bins to show how the result changes.