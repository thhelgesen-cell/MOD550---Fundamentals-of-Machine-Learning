# Synthetic pump dataset

The produced dataset contains 500 simulated pump observations. Each observation belongs to one of three operating modes: `low_flow`, `normal_flow` and `high_flow`. The operating modes is selected randomly, but it affects the expected flow rate. Fix random seed 12 is used so the dataset can be
generated again.

| Feature | Type | Unit | Generation |
|---|---|---|---|
| Operating mode | Categorical | - | Randomly selected from `low_flow`, `normal_flow` and `high_flow`, with equal probabilities. The mode determines the average flow rate, giving the dataset known groups that can later be compared with clustering results. |
| Flow rate | Numerical | m³/h | Normally distributed within each operating mode, with mean `80` for `low_flow`, `100` for `normal_flow` and `120` for `high_flow`. All three modes use standard deviation `5`. These means were chosen to create distinct groups while still allowing some overlap. |
| Vibration | Numerical | mm/s | Lognormally distributed using `mean=1` and `sigma=0.5`. A lognormal distribution was chosen to create a clearly right-skewed feature instead of another symmetric feature. |
| Suction pressure | Numerical | bar | Normally distributed around `3.0` with standard deviation `0.05`. The small standard deviation relative to the mean was chosen to make this the almost constant feature in the dataset. |
| Discharge pressure | Numerical | bar | Depends on flow rate according to `10 - 0.04 * (flow_rate - 100) + ε`, where `ε` is normally distributed noise with mean `0` and standard deviation `0.1` bar. The negative relationship was chosen so discharge pressure decreases when flow increases. The noise makes the relationship less perfect. This is a simplified relationship chosen for the simulation. |
| Bearing temperature | Numerical | °C | Normally distributed around `65` with standard deviation `3`. This is a symmetric feature and is generated independently of operating mode and the other measurements. |

## Relationships in the data

Operating mode affects flow rate and gives the dataset three known groups. The operating mode labels will not be used as input for clustering, but can be used afterwards to compare with the clustering results.

Flow rate is generated from three normal distributions with different means, one for each operating mode. This gives some overlap between the groups.

Discharge pressure depends on flow rate and is used as the numerical target for regression. Because flow rate depends on operating mode, discharge pressure is also indirectly affected by operating mode.

Vibration, suction pressure and bearing temperature are generated independently of operating mode.

## Task 4: Distributions

(TASK 4 REDONE)
## Number of bins

I chose 25 bins for the histogram-based calculations. The course material emphasizes that coarse binning may hide distributional detail, while finer binning becomes more sensitive to the available sample size. With 500 observations, 25 bins gives a reasonable balance between resolution and stability.

The effect of the number of bins on entropy will be examined separately by varying the bin count.



### Categorical variable

The `operating_mode` feature is categorical and is therefore treated differently
from the numerical features. Mean, standard deviation, skewness, PDF and CDF are
not calculated for this variable, because the category labels are not numerical
measurements.

Instead, the number of observations in each category is counted and shown in a
frequency bar chart.

(UNDER HER ER OLD)



I use 20 equally spaced bins for each numerical feature, covering that
feature's observed range. With 500 observations, this is a simple compromise
between showing the shape of the distributions and having too few
observations in each bin. Some bins may still contain few or no observations.

The probability density function (PDF) is based on the histogram counts and
bin widths, and is normalised so that the total area is 1. The cumulative
distribution function (CDF) is found by adding the bin probabilities from
left to right.

The standard deviation uses division by `N`. Skewness describes how asymmetric
a distribution is. For constant data, skewness is undefined and the function
returns `NaN`.

Bearing temperature provides a clear example of a symmetric, normally
distributed feature. Flow rate is also symmetric in theory, but its three
groups produce several peaks. A symmetric distribution does not have to be
a single normal distribution.

Entropy is calculated from the bin probabilities using logarithm base 2, so
the result is given in bits. Empty bins are skipped because their contribution
to entropy is zero.

`Operating mode` is categorical, so it is shown as a frequency bar chart
instead of using numerical statistics such as mean and standard deviation.

Entropy depends on the chosen number of bins. The vibration entropy is
therefore also plotted for different numbers of bins to show how the result
changes.

## Task 5: What is entropy good for?

The entropy values for the numerical features, using 20 bins, are:

| Feature | Entropy (bits) |
|---|---:|
| Flow rate | 4.146 |
| Vibration | 2.918 |
| Suction pressure | 3.839 |
| Discharge pressure | 4.130 |
| Bearing temperature | 3.929 |

These values use the generation order shown in the code: operating mode,
flow rate, vibration, suction pressure, discharge pressure and bearing
temperature, with `n=500` and seed `12`.

`Suction pressure` is the almost constant feature. Its standard deviation is
only about `0.0488` bar, but its entropy is still `3.839` bits. This happens
because its 20 bins cover its own narrow range, so even small variations are
spread over several bins. `Flow rate` has a standard deviation of about
`17.013` m³/h and an entropy of `4.146` bits. The standard deviations have
different units and should not be compared as if they measured the same
physical quantity.

If I had to choose between these two sensors for identifying operating mode
in this simulation, I would keep the flow rate sensor. Flow depends on the
operating mode, while suction pressure does not. This also shows that entropy
does not directly measure the physical size of the variation or how useful
a feature is for a particular question.

An entropy of 0 means that all probability is in one bin. If that bin is
already known, no new measurement is needed to predict it. If a sensor is
known to be constant but its value is unknown, one measurement identifies
the bin. However, observing identical values in a finite dataset does not
prove that future measurements will always be the same.

For vibration, the entropy is `2.918` bits. This describes a theoretical
minimum average information requirement of about three binary questions
per observation. An actual sequence of yes/no questions need not achieve
exactly this average. For comparison, 20 equally likely bins would have
entropy `log2(20)`, approximately `4.322` bits. The lower vibration entropy
makes sense because the observations are concentrated in relatively few
bins rather than being evenly distributed across all 20 bins.

To compare entropy with standard deviation, I rescaled suction pressure by
multiplying it by 1000 and kept flow rate unchanged. The suction pressure
standard deviation changed from approximately `0.048787` to `48.787164`,
which is a factor of 1000. Its entropy stayed the same at `3.839` bits.

This result uses 20 bins covering the rescaled data's own range, so the bin
edges also scale by 1000 and the bin probabilities stay the same. The same
result would not necessarily hold if the original bin edges were kept fixed.
Standard deviation depends on the physical scale of the values. Histogram
entropy describes the probabilities of the chosen bins, rather than the
physical size or unit of the variation.

If I could keep only two numerical features for a general description of the
simulated pump observations, I would keep `Flow rate` and `Vibration`. Flow
shows the operating groups, while vibration describes a separate type of
variation. In this simulation, vibration does not help predict discharge
pressure, so this choice should not be interpreted as selecting the two
best regression predictors.

Entropy alone is not enough to choose features, because it does not show
whether two features contain much of the same information or whether they
are relevant to the intended use. For example, `Flow rate` and
`Discharge pressure` are strongly related, so they contain some overlapping
information. In regression, however, discharge pressure is the target and
flow rate is a useful predictor; their relationship is then exactly what
the model is intended to learn.


(UNDER HER ER NY TASK 5)
## Task 5: What is entropy good for?

The entropy values for the numerical features, using 25 bins, are:

| Feature | Entropy (bits) |
|---|---:|
| Flow rate | 4.445 |
| Vibration | 3.217 |
| Suction pressure | 4.156 |
| Discharge pressure | 4.449 |
| Bearing temperature | 4.233 |

Entropy describes uncertainty in the distribution of a feature. It does not directly
describe the physical size of the variation.

### Almost constant feature and a wider feature

`Suction pressure` is the almost constant feature. Its standard deviation is only
about 0.049 bar, but its entropy is still 4.156 bits.

`Flow rate` has a much larger standard deviation of about 17.013 m³/h and an
entropy of 4.445 bits.

This shows that standard deviation and entropy describe different things.
Standard deviation describes the spread of the measured values on their physical
scale, while the histogram entropy depends on how the observations are distributed
between the chosen bins.

The entropy also depends on the binning. Here, 25 bins are used for all numerical
features. Changing the number or definition of the bins can change the entropy.

If I had to choose between these two sensors for identifying operating mode in
this simulated dataset, I would keep the flow rate sensor. Flow rate depends on
operating mode, while suction pressure was generated to remain almost constant.
This also shows that entropy alone does not tell us how useful a feature is for
a specific purpose.

### What does entropy 0 mean?

An entropy of 0 means that all probability is concentrated in one bin. There is
therefore no uncertainty about which bin the next observation will fall into.

If the constant value is not already known, one measurement is enough to identify
the bin. Repeating the same measurement does not provide new information.

### Entropy in bits

For vibration, the entropy is 3.217 bits.

Entropy in bits can be interpreted as the average number of yes/no questions
needed to determine which bin the next observation falls into. An entropy of about
3.2 bits therefore corresponds to about three yes/no questions on average.

If all 25 bins were equally likely, the entropy would be:

`log2(25) = 4.644 bits`

The vibration entropy is lower than this. This makes sense because the vibration
values are not distributed equally over all 25 bins. Most observations are
concentrated in the lower part of the range, while fewer observations occur in
the long right tail.

### Rescaling, standard deviation and entropy

To compare standard deviation and entropy, suction pressure can be multiplied
by 1000.

The original standard deviation is approximately:

`0.049 bar`

After multiplying the values by 1000, the standard deviation becomes
approximately:

`49`

The standard deviation therefore also changes by a factor of 1000.

With the same number of bins covering the rescaled data range, the entropy stays
at 4.156 bits. The numerical scale has changed, but the relative frequencies in
the bins remain the same.

This shows that standard deviation depends on the physical scale of the values,
while histogram entropy describes the uncertainty in the probability distribution
over the chosen bins. Entropy therefore sees how probability is distributed, but
it ignores the physical size and unit of the measurements.

### Which two features would I keep?

If I could keep only two numerical features for a general description of the
simulated pump data, I would keep `flow_rate` and `vibration`.

Flow rate contains information about the different operating modes. Vibration
describes another type of variation and has a clearly different, right-skewed
distribution.

I would not simply select the two features with the highest entropy.
`Flow_rate` and `discharge_pressure` both have high entropy, but they are strongly
related in this dataset. Correlated variables can contain much of the same
information, so keeping both may give partly overlapping information.

Entropy alone is therefore not enough for feature selection. It describes the
uncertainty within each individual feature, but it does not tell us whether
features are correlated or whether a feature is relevant to the intended use.

## Test log

During development, `data_tools.py` was checked using:

    pylint .\project_2_a_rebuild\data_tools.py
    pydocstyle .\project_2_a_rebuild\data_tools.py
    pycodestyle .\project_2_a_rebuild\data_tools.py

### Test run 1

Pylint score: **1.11/10**

The function was still under development. Most reported issues were related to formatting, including spacing, blank lines, indentation, long lines and docstring formatting.

### Test run 2

Pylint score: **8.89/10**

After completing most of `synthetic_data()` and cleaning up the code, the score increased considerably. Remaining issues were mainly formatting and style warnings.

### Test run 3

Pylint score: **8.33/10**

Further formatting changes were made. Remaining warnings included docstring formatting, indentation, spacing and line length.

### Test run 4

Pylint score: **7.22/10**

The number of reported style issues was reduced, although the pylint score temporarily decreased. Remaining issues were mainly trailing whitespace and formatting.

### Test run 5

Pylint score: **8.33/10**

Most remaining warnings were related to the function docstring and whitespace.

### Latest test

Pylint score: **10.00/10**

The main code and pylint issues are now resolved.

`pydocstyle` is also cleaned up after correcting the function docstring.

A remaining `pycodestyle` warning (`W293`) reports whitespace on a blank line. This is only a formatting issue and does not affect the functionality of the program. Further cosmetic cleanup can be done later.

At this stage, `synthetic_data()` is implemented and returns the generated pump dataset as a dictionary.