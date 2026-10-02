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

### Number of bins

I chose 25 bins for the histogram-based calculations. The course material emphasizes that coarse binning may hide distributional detail, while finer binning becomes more sensitive to the available sample size. With 500 observations, 25 bins gives a reasonable balance between resolution and stability.

The effect of the number of bins on entropy will be examined separately by varying the bin count.

### Categorical variable

The `operating_mode` feature is categorical and is therefore treated differently
from the numerical features. Mean, standard deviation, skewness, PDF and CDF are
not calculated for this variable, because the category labels are not numerical
measurements.

Instead, the number of observations in each category is counted and shown in a
frequency bar chart.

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

The difference in physical spread can also be seen in the histograms:

![Suction pressure histogram](figures/suction_pressure_histogram.png)

![Flow rate histogram](figures/flow_rate_histogram.png)

This shows that standard deviation and entropy describe different things.
Standard deviation describes the spread of the measured values on their physical
scale, while the histogram entropy depends on how the observations are distributed
between the chosen bins.

The entropy also depends on the binning. Here, 25 bins are used for all numerical
features. Changing the number or definition of the bins can change the entropy.

The effect of changing the number of bins can be seen for the vibration feature:

![Entropy versus number of bins](figures/vibration_entropy_bins.png)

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

The relationship between flow rate and discharge pressure can be seen in the
two-dimensional plot:

![Flow rate versus discharge pressure](figures/flow_rate_vs_discharge_pressure.png)

Entropy alone is therefore not enough for feature selection. It describes the
uncertainty within each individual feature, but it does not tell us whether
features are correlated or whether a feature is relevant to the intended use.


## Task 6: KL divergence

KL divergence was used to compare probability distributions.

Before comparing flow rate and vibration, both features were standardized to
mean 0 and standard deviation 1. This was done so the comparison is based on
the shape of the distributions instead of their different units.

The same 25 bins were used for both distributions.

The results were:

- Flow rate → vibration: 1.980 bits
- Vibration → flow rate: 1.766 bits

The values are different. This shows that KL divergence is asymmetric, meaning
that changing the order of the two distributions changes the result.

If a probability in `q` was equal to zero, a small value (`1e-12`) was used
instead. This avoids division by zero, but slightly changes the original
distribution.

Each numerical feature was also compared with a Gaussian distribution with
the same mean and standard deviation.

The KL divergence values were:

| Feature | KL divergence to Gaussian |
|---|---:|
| Flow rate | 0.256 |
| Vibration | 0.248 |
| Suction pressure | 0.019 |
| Discharge pressure | 0.198 |
| Bearing temperature | 0.041 |

Suction pressure had the lowest KL divergence and was therefore the feature
closest to a Gaussian distribution.

This does not fully agree with skewness alone. Flow rate had skewness close to
zero, but a larger KL divergence. This is because skewness mainly describes
symmetry, while KL divergence compares more of the full distribution shape.


## Task 7: Is KL a distance?

KL divergence can be used to compare two probability distributions, but it is
not a true distance metric.

A metric should satisfy four properties:

- Non-negativity: the distance cannot be negative.
- Identity: the distance from something to itself must be zero.
- Symmetry: the distance from P to Q must be the same as from Q to P.
- Triangle inequality: going directly from P to R should not be larger than
  going from P to Q and then from Q to R.

KL divergence satisfies non-negativity and identity, but it does not satisfy
symmetry. In Task 6 I found:

- D_KL(flow || vibration) = 1.980 bits
- D_KL(vibration || flow) = 1.766 bits

These values are different, so KL is asymmetric.

To check the triangle inequality, I used three simple distributions:

`P = [0.9, 0.1]`

`Q = [0.5, 0.5]`

`R = [0.1, 0.9]`

The KL divergences were approximately:

- D_KL(P || Q) = 0.531 bits
- D_KL(Q || R) = 0.737 bits
- D_KL(P || R) = 2.536 bits

The triangle inequality would require:

`D_KL(P || R) <= D_KL(P || Q) + D_KL(Q || R)`

but:

`2.536 > 0.531 + 0.737 = 1.268`

The triangle inequality therefore does not hold in this example.

Using KL as if it were a normal distance could therefore give a wrong
impression. For example, the comparison between flow rate and vibration changes
when the order is reversed. A normal distance should not behave this way.

KL divergence is still useful when the goal is to compare probability
distributions and measure how different one distribution is from another.
When a true distance metric is needed, a metric such as Euclidean distance can
be used instead.

## Task 8: Clustering

The purpose of the clustering was to investigate whether the three generated
operating modes could be recovered without using the `operating_mode` labels as
input.

I selected `flow_rate` and `discharge_pressure` as clustering features.
Flow rate is directly affected by operating mode, while discharge pressure
depends on flow rate and is therefore also related to the operating condition.
The two variables are correlated, so they contain partly overlapping
information, but both describe the operating behaviour of the simulated pump.

Before clustering, both features were standardized to mean 0 and standard
deviation 1. This prevents a feature with larger numerical values or units from
automatically having more influence on distance calculations.

### K-means and Gaussian Mixture Model

I compared k-means and a Gaussian Mixture Model (GMM), using three clusters in
both cases.

K-means assigns observations to the nearest cluster centre and tries to reduce
variation within the clusters. GMM instead represents each cluster using a
Gaussian distribution and allows clusters to have different covariance and to
overlap.

The results were:

| Method | Cluster sizes | Silhouette score | Adjusted Rand Index |
|---|---|---:|---:|
| K-means | 176, 162, 162 | 0.659 | 0.924 |
| GMM | 181, 164, 155 | 0.654 | 0.907 |

Both methods produced clusters that were close to the known operating modes.
For my purpose, k-means performed slightly better. It had both a slightly higher
silhouette score and a slightly higher agreement with the known operating
modes.

GMM is still a reasonable method because the generated flow-rate groups are
based on Gaussian distributions and GMM allows more flexible cluster shapes.
However, for this particular dataset, the additional flexibility did not give a
better result.

Neither k-means nor GMM labels observations as noise points. All 500
observations are therefore assigned to a cluster.

The silhouette score is an internal clustering score. A larger value indicates
that observations are generally closer to their own cluster than to other
clusters. The score is not defined when there is only one cluster, or when every
observation forms its own cluster.

A high silhouette score alone does not prove that clusters are scientifically
meaningful. It only describes separation based on the features supplied to the
algorithm.

### K-means clustering

![K-means clustering](figures/kmeans_clusters.png)

### Gaussian Mixture Model clustering

![GMM clustering](figures/gmm_clusters.png)

### Deliberately bad clustering

To deliberately produce a bad result, I used `flow_rate` together with
`suction_pressure`, but multiplied suction pressure by 1000 and did not
standardize the data.

Suction pressure was generated independently of operating mode and should not
be useful for identifying the three groups. Multiplying it by 1000 makes this
irrelevant feature dominate the distance calculation.

The result was:

| Method | Cluster sizes | Silhouette score | Adjusted Rand Index |
|---|---|---:|---:|
| Bad k-means | 108, 225, 167 | 0.389 | 0.001 |

The Adjusted Rand Index is almost zero, showing that the produced clusters have
almost no agreement with the known operating modes.

![Deliberately bad clustering](figures/bad_clustering.png)

This demonstrates that a valid clustering algorithm can still produce a
meaningless result if the input data or preprocessing is unsuitable. The result
can depend strongly on feature units, scaling and feature selection.

The deliberately bad example also shows why an internal score should not be
used alone. A clustering method can find geometrically separated groups even if
those groups do not answer the scientific question.

Some uncertainty still remains because clustering has no knowledge of the true
physical meaning of a group. The interpretation depends on the selected
features, preprocessing, model assumptions and the question being investigated.

## Task 9: Linear regression: useful even when wrong?

The prediction question is whether discharge pressure can be predicted from
flow rate.

The numerical target is `discharge_pressure` in bar, and the main predictor is
`flow_rate` in m³/h.

The known generating relationship in the synthetic data is:

`discharge_pressure = 10 - 0.04 * (flow_rate - 100) + noise`

which can also be written as:

`discharge_pressure = 14 - 0.04 * flow_rate + noise`

The noise was generated from a normal distribution with mean 0 and standard
deviation 0.1 bar.

### Data splitting

The data were split into:

- 60% training data
- 20% validation data
- 20% final test data

With 500 observations, this gives 300 training observations, 100 validation
observations and 100 test observations.

The split was made before fitting the regression models. The training data were
used for fitting, the validation data were used to compare and diagnose the
models, and the final test set was reserved for the final evaluation.

### Sensible linear model

The sensible model used `flow_rate` to predict `discharge_pressure`.

The fitted coefficient was:

`-0.0399 bar per (m³/h)`

and the intercept was:

`13.9848 bar`

These values are very close to the known generating relationship, where the
coefficient is -0.04 and the intercept is 14.

The validation results were:

| Model | MAE [bar] | RMSE [bar] | R-squared |
|---|---:|---:|---:|
| Sensible model | 0.0636 | 0.0811 | 0.9860 |
| Baseline | 0.6028 | 0.6994 | -0.0443 |
| Deliberately wrong model | 0.6085 | 0.7021 | -0.0523 |

The sensible model performs much better than the baseline and explains most of
the variation in the validation data.

The observed-versus-predicted plot shows that the predictions lie close to the
ideal diagonal line:

![Sensible model observed versus predicted](figures/sensible_observed_vs_predicted.png)

The residuals are also distributed around zero without a strong systematic
pattern:

![Sensible model residuals](figures/sensible_residuals.png)

This supports the conclusion that a linear model is suitable for this synthetic
relationship.

### Baseline model

The baseline ignores all predictors and always predicts the mean discharge
pressure from the training data.

This provides a simple reference for deciding whether the regression model is
actually learning useful information.

On the validation data, the baseline had an RMSE of 0.6994 bar, compared with
0.0811 bar for the sensible model.

The negative validation R-squared value of -0.0443 means that the baseline
performs slightly worse on this validation set than simply using the mean of
the validation targets themselves. The baseline is still useful as a fixed
reference because it was constructed using only the training-target mean.

### Deliberately wrong model

For the deliberately wrong model, I used `bearing_temperature` as the only
predictor for `discharge_pressure`.

This violates the known relationship in the generated dataset. Bearing
temperature was generated independently of discharge pressure, while the
important predictor `flow_rate` was deliberately omitted.

The fitted coefficient was:

`-0.0243 bar/°C`

and the intercept was:

`11.5845 bar`

Despite producing a fitted line, the model gives poor predictions. Its
validation RMSE is 0.7021 bar, which is slightly worse than the baseline RMSE
of 0.6994 bar.

The observed-versus-predicted plot makes the failure clear:

![Wrong model observed versus predicted](figures/wrong_observed_vs_predicted.png)

The predictions remain close to approximately 10 bar even though the observed
discharge pressure varies over a much wider range.

The residual plot also shows much larger prediction errors than for the
sensible model:

![Wrong model residuals](figures/wrong_residuals.png)

The wrong model therefore demonstrates that fitting a valid regression
algorithm does not guarantee that the chosen predictor is scientifically
meaningful.

### Final test results and generalisation

After the model choices had been made using the training and validation data,
the models were evaluated on the final test set.

| Model | MAE [bar] | RMSE [bar] | R-squared |
|---|---:|---:|---:|
| Sensible model | 0.0817 | 0.0985 | 0.9765 |
| Baseline | 0.5522 | 0.6425 | -0.0007 |
| Deliberately wrong model | 0.5608 | 0.6528 | -0.0330 |

The sensible model still performs very well on unseen test data. The test
R-squared value of 0.9765 is close to the validation value of 0.9860, which
indicates that the model generalises well to new observations from the same
generated process.

The deliberately wrong model remains approximately as poor as the baseline on
the test data. This agrees with the known data-generating process because
bearing temperature contains no direct information about discharge pressure.

### Can the wrong model still be useful?

The wrong model is not useful as a predictor of discharge pressure.

However, it is still useful as a diagnostic example. Because bearing
temperature was deliberately generated independently of discharge pressure,
the model acts as a negative control.

Its performance is approximately the same as the baseline, showing what happens
when an irrelevant predictor is used and the important predictor is omitted.

This makes the wrong model useful for demonstrating that a regression algorithm
can produce coefficients and predictions even when the input does not contain
meaningful predictive information.

The wrong model fails when accurate prediction of discharge pressure is
required. In this dataset, flow rate is necessary for capturing the known
relationship.

## Task 10: Generic validation tests

The validation tests are used to check whether the code behaves correctly beyond
the specific pump dataset.

They can check whether functions satisfy expected properties, but they cannot
prove that a model is scientifically meaningful or suitable for a specific
problem.

### Validation tests

| Function or claim | Test input or transformation | Expected property | Assumptions | Tolerance and reason | Failure detected | Limitation |
|---|---|---|---|---|---|---|
| PDF calculation | Simple numerical data with four bins | Total PDF area is 1 | Histogram bins cover the data | `np.isclose`, because floating-point calculations are not always exact | Incorrect PDF normalisation | Does not show whether the chosen number of bins is suitable |
| CDF calculation | Simple numerical data with four bins | CDF never decreases and ends at 1 | Input contains valid numerical values | `np.isclose` for the final value | Incorrect cumulative probabilities | Does not show whether the distribution is meaningful |
| Regression workflow | Data generated exactly as `y = 2x + 1` | Coefficient = 2, intercept = 1, MAE and RMSE = 0, R-squared = 1 | Relationship is exactly linear and contains no noise | `np.isclose`, because of floating-point calculations | Errors in splitting, fitting, prediction or evaluation | Only checks a simple linear case |
| Regression data leakage | Change only target values belonging to the test set | The fitted training model must not change | Same split and random state are used | `np.isclose` and `np.allclose` | Test targets influencing model fitting | Does not detect every possible type of leakage |

### Deliberately corrupted input

The integrity tests also include deliberately corrupted data.

For example, one flow rate is changed to:

`-100`

This is outside the allowed range. The test checks that the integrity function
reports the dataset as invalid.

This shows that the test can detect an incorrect input and does not only pass
valid datasets.

### Code correctness and model suitability

Passing the tests means that the tested code behaves according to the expected
properties. It does not mean that every model produced by the code is useful.

The deliberately bad clustering model from Task 8 is one example. The clustering
code runs correctly and returns one cluster label for every observation.
However, the Adjusted Rand Index was only 0.001, and the plot showed that the
clusters followed the irrelevant suction pressure instead of the known operating
modes.

The deliberately wrong regression model from Task 9 also runs correctly. The
model can be fitted and produces predictions without errors. However, its test
R-squared was -0.0330 and its RMSE was 0.6528 bar, which was slightly worse than
the baseline RMSE of 0.6425 bar.

These examples show the difference between code correctness and model
suitability. The code can work correctly even when the model is a poor choice
for the question.

### Running the complete test suite

The complete test suite can be run from `project_2_a` with:

`pytest`

The current result is:

`14 passed`