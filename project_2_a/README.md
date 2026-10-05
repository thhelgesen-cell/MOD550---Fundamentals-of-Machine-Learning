# Project 2A – Synthetic pump data

## Task 2: Dataset and relationships

I generated 500 pump observations with five numerical features and one categorical variable. I used random seed 12 so the data can be generated again.

| Feature | Type | Unit | How it was generated and why |
|---|---|---|---|
| Operating mode | Categorical | – | Equal chance of `low_flow`, `normal_flow` or `high_flow`. These are the known groups. |
| Flow rate | Numerical | m³/h | Normal distribution within each mode, with means 80, 100 and 120 and standard deviation 5. This creates three groups with some overlap. |
| Vibration | Numerical | mm/s | Lognormal distribution with underlying normal parameters `mean=1`, `sigma=0.5`. This gives a clearly right-skewed feature. |
| Suction pressure | Numerical | bar | Normal distribution with mean 3.0 and standard deviation 0.05. This is the almost constant feature. |
| Discharge pressure | Numerical | bar | `10 - 0.04 * (flow_rate - 100) + noise`, with normal noise of mean 0 and standard deviation 0.1 bar. This gives a negative relationship with flow rate. |
| Bearing temperature | Numerical | °C | Normal distribution with mean 65 and standard deviation 3. This is a symmetric feature. |

Discharge pressure is the regression target. Operating mode affects flow rate and therefore indirectly affects discharge pressure. Vibration, suction pressure and bearing temperature are generated independently of the modes and each other. The relationships are simplified choices for this simulation.

The operating-mode labels are kept out of the clustering inputs and used afterwards to check the results.

## Task 3: Data integrity

The integrity function checks missing columns, NaN values, values outside supplied ranges and duplicate observations. It returns a report and prints a message. It assumes non-empty, equally sized columns and does not check every possible problem, such as incorrect data types or physical relationships.

The tests check valid data and four deliberately introduced problems: NaN, a duplicate, an impossible value and a missing column.

## Task 4: Distributions

I used 25 bins for the numerical histograms, PDF, CDF and entropy calculations. With 500 observations, this gives some detail without dividing the data into too many small groups. The effect of bin count is checked separately in Task 5.

The program prints mean, standard deviation, skewness and entropy for each numerical feature. It also saves histograms, PDF and CDF plots in `figures/`.

Operating mode is categorical, so I used a frequency bar chart. A numerical mean, standard deviation or continuous PDF would not have a useful meaning for these labels.

## Task 5: What is entropy good for?

| Feature | Entropy [bits] |
|---|---:|
| Flow rate | 4.445 |
| Vibration | 3.217 |
| Suction pressure | 4.156 |
| Discharge pressure | 4.449 |
| Bearing temperature | 4.233 |

### Almost constant and wider features

Suction pressure has a standard deviation of about 0.049 bar, but its entropy is still 4.156 bits. Flow rate has a standard deviation of about 17.013 m³/h and entropy of 4.445 bits.

![Suction pressure histogram](Assigment-0/project_2_a/figures/suction_pressure_histogram.png)

![Flow rate histogram](Assigment-0/project_2_a/figures/flow_rate_histogram.png)

The units are different, so the standard deviations are not directly comparable as physical quantities. Still, suction pressure varies very little relative to its mean. Its entropy is not close to zero because its 25 bins cover its own narrow range. Histogram entropy describes how probability is distributed between bins, not how large the physical changes are.

For identifying operating mode, I would keep the flow sensor. Flow rate depends on the mode, while suction pressure does not. Entropy alone does not tell me which sensor answers my question.

### Zero entropy and bits

Entropy is zero when all probability is in one bin. Once that bin is known, more observations give no new information about bin membership. If the sensor is truly constant but its value is unknown, one reading gives the value.

Vibration has an entropy of 3.217 bits. This is below the maximum `log2(25) = 4.644 bits` for 25 equally likely bins. That makes sense because most vibration values are in the lower part of the range, with fewer in the right tail. In terms of yes/no questions, entropy gives a theoretical lower bound on the average information needed to identify a bin; it does not mean exactly three questions are enough for each observation.

### Rescaling and bin count

Multiplying suction pressure by 1000 changes its standard deviation from about 0.049 to 49. Flow rate is unchanged. If the same 25 bins follow the rescaled suction-pressure range, the bin frequencies stay the same and its entropy remains 4.156 bits.

Standard deviation follows the numerical scale. Histogram entropy captures the distribution of probability across bins, but ignores the physical units and distances between values. Changing the bins can change the entropy:

![Vibration entropy versus bin count](Assigment-0/project_2_a/figures/vibration_entropy_bins.png)

### Which two features would I keep?

For a general description of the pump data, I would keep flow rate and vibration. Flow rate describes the operating modes, while vibration adds an independent, right-skewed measurement. Discharge pressure has high entropy too, but is strongly related to flow rate and adds partly overlapping information.

![Flow rate and discharge pressure](Assigment-0/project_2_a/figures/flow_rate_vs_discharge_pressure.png)

## Task 6: KL divergence

I standardized flow rate and vibration to mean 0 and standard deviation 1, then compared their probabilities on the same 25 bins. This compares distribution shapes without mixing their original units.

| Comparison | KL divergence [bits] |
|---|---:|
| Flow rate → vibration | 1.980 |
| Vibration → flow rate | 1.766 |

Reversing the comparison changes the result, so KL divergence is asymmetric.

When `p > 0` and `q = 0`, the mathematical KL divergence is infinite. My function replaces zero values of `q` with `1e-12` to return a finite approximation. The result then depends on this choice, so it should not be treated as the exact divergence of the original distributions.

I also compared each feature with a Gaussian having the same mean and standard deviation. Gaussian bin probabilities are approximated at bin centres and normalized over the selected range.

| Feature | KL divergence to Gaussian [bits] |
|---|---:|
| Flow rate | 0.256 |
| Vibration | 0.248 |
| Suction pressure | 0.019 |
| Discharge pressure | 0.198 |
| Bearing temperature | 0.041 |

Suction pressure was closest to the Gaussian comparison. Flow rate has skewness close to zero but a larger KL divergence: a distribution can be roughly symmetric without being Gaussian.

## Task 7: Is KL a distance?

KL can measure a difference between probability distributions, but it is not a metric. For normalized distributions, its mathematical definition has these properties:

| Metric property | Does KL satisfy it? |
|---|---|
| Non-negativity | Yes: `D_KL(P || Q) >= 0`. |
| Identity | Yes: it is zero if and only if `P = Q`. |
| Symmetry | No: reversing P and Q can change the result. |
| Triangle inequality | No: it does not always hold. |

For `P = [0.9, 0.1]`, `Q = [0.5, 0.5]` and `R = [0.1, 0.9]`, I obtained:

| Calculation | Result [bits] |
|---|---:|
| D_KL(P \|\| Q) | 0.531 |
| D_KL(Q \|\| R) | 0.737 |
| D_KL(P \|\| R) | 2.536 |

The triangle inequality fails because `2.536 > 0.531 + 0.737 = 1.268`.

In my pump data, calling KL an ordinary distance would suggest that the separation between flow rate and vibration is both 1.980 and 1.766, depending on the order. There is no single symmetric distance here.

KL is useful when I want a directional comparison of probability distributions, for example when checking an observed distribution against a Gaussian model. If I need a metric, Euclidean distance between probability vectors on the same bins is one option, although it measures a different kind of difference.

## Task 8: Clustering

I used flow rate and discharge pressure to investigate whether clustering could recover the three operating modes. Both describe the operating condition, although they are correlated. I standardized them so their units would not decide their influence on distances.

K-means uses distance to cluster centres and works best with compact groups of similar spread. GMM models Gaussian components and allows different covariance shapes and overlap. Neither method detects noise points. I chose three clusters because the generated data have three known modes.

| Method | Cluster sizes | Silhouette score | Adjusted Rand Index |
|---|---|---:|---:|
| K-means | 176, 162, 162 | 0.659 | 0.924 |
| GMM | 181, 164, 155 | 0.654 | 0.907 |

![K-means](Assigment-0/project_2_a/figures/kmeans_clusters.png)

![GMM](Assigment-0/project_2_a/figures/gmm_clusters.png)

Both recovered the operating modes fairly well. K-means worked slightly better by both scores. GMM was a reasonable choice because the groups were generated from Gaussian distributions, but its extra flexibility did not improve this result.

The silhouette score describes separation in the supplied feature space. It is undefined with only one cluster or one cluster per observation. A high score does not prove that the groups have a useful physical meaning.

### Deliberately bad clustering

I used flow rate and suction pressure, multiplied suction pressure by 1000 and left the data unstandardized. This makes an irrelevant feature dominate the distance calculation.

| Method | Cluster sizes | Silhouette score | Adjusted Rand Index |
|---|---|---:|---:|
| Bad k-means | 108, 225, 167 | 0.389 | 0.001 |

![Bad clustering](Assigment-0/project_2_a/figures/bad_clustering.png)

The ARI is almost zero, so these clusters do not recover the operating modes. The algorithm still finds some geometric separation, but it answers the wrong question. This shows why units, feature selection and scaling matter. Even with sensible inputs, interpreting a cluster still depends on the chosen features and model assumptions.

## Task 9: Linear regression

My question was whether flow rate [m³/h] could predict discharge pressure [bar]. The known relationship is `discharge_pressure = 14 - 0.04 * flow_rate + noise`, with noise standard deviation 0.1 bar.

### Split and models

I used a fixed random 60/20/20 split: 300 training, 100 validation and 100 test observations. A random split fits this example because the observations were generated independently from the same process, without a time order. It leaves most data for fitting and separate data for validation and final evaluation.

All models use the same split. The sensible ordinary least-squares model uses flow rate and includes an intercept. The baseline always predicts the training-target mean. For the deliberately wrong model, I omitted flow rate and used bearing temperature, which was generated independently of the target.

| Model | Coefficient | Intercept [bar] |
|---|---|---:|
| Sensible model | -0.0399 bar per (m³/h) | 13.9848 |
| Wrong model | -0.0243 bar/°C | 11.5845 |

The sensible coefficients are close to the generating values of -0.04 and 14.

### Validation results

| Model | MAE [bar] | RMSE [bar] | R² |
|---|---:|---:|---:|
| Sensible model | 0.0636 | 0.0811 | 0.9860 |
| Baseline | 0.6028 | 0.6994 | -0.0443 |
| Wrong model | 0.6085 | 0.7021 | -0.0523 |

The sensible model is much better than the baseline. The wrong model is slightly worse than the baseline, which agrees with the known lack of a relationship. Negative R² means the prediction errors are larger than when using the mean of the evaluated targets. The baseline still uses only the training mean.

### Final test results and plots

| Model | MAE [bar] | RMSE [bar] | R² |
|---|---:|---:|---:|
| Sensible model | 0.0817 | 0.0985 | 0.9765 |
| Baseline | 0.5522 | 0.6425 | -0.0007 |
| Wrong model | 0.5608 | 0.6528 | -0.0330 |

The following plots use the final test set, not the validation set.

![Sensible model: test predictions](Assigment-0/project_2_a/figures/sensible_observed_vs_predicted.png)

![Sensible model: test residuals](Assigment-0/project_2_a/figures/sensible_residuals.png)

![Wrong model: test predictions](Assigment-0/project_2_a/figures/wrong_observed_vs_predicted.png)

![Wrong model: test residuals](Assigment-0/project_2_a/figures/wrong_residuals.png)

The sensible model keeps a high R² on unseen observations from the same simulated process. Its predictions follow the observations, while the wrong model stays near 10 bar and has much larger errors. This supports using a linear model for the known relationship, but says nothing about performance on a real pump.

The wrong model is useful as a negative control: its validation RMSE of 0.7021 bar is almost the same as the baseline's 0.6994 bar. It shows what happens when I use an irrelevant predictor. It is not useful when accurate discharge-pressure predictions are needed.

## Task 10: Generic validation tests

The tests check properties that should also hold for other data. They cannot prove that a model answers a useful scientific question.

| Function or claim | Test input or change | Expected property | Assumptions | Tolerance and reason | Failure detected | Limitation |
|---|---|---|---|---|---|---|
| PDF | Simple data, four bins | Area is 1, including bin widths | Bins cover the data | `np.isclose`; rounding error | Incorrect normalization | Does not justify bin choice |
| CDF | Simple data, four bins | Never decreases; ends at 1 | Valid numerical data | Exact monotonicity; `np.isclose` at 1 | Incorrect cumulative probabilities | Does not check scientific meaning |
| Regression workflow | `y = 2x + 1` | Slope 2, intercept 1, zero errors, R² 1 | Exact linear data with varying targets | `np.isclose`; rounding error | Fitting, prediction or evaluation errors | Only a simple linear case |
| Regression leakage | Change only test targets | Training data and fitted model unchanged | Fixed split and random state | `np.isclose` and `np.allclose`; rounding error | Test targets affecting fitting | Not every type of leakage |

These checks use NumPy's default tolerances. For example, the integrity test changes one flow value to -100 and asserts that the data are invalid. Other tests check known statistical results and the remaining corrupted inputs.

For the bad clustering, ARI = 0.001 exposes the failure. A basic correctness check such as returning one valid cluster label per observation can still pass: labels can be correctly produced without matching the operating modes. This is a discussion of a check, not an additional implemented clustering test.

For the wrong regression, validation RMSE worse than the baseline exposes the failure. Keeping the model unchanged when only test targets change is still a valid correctness requirement. The suite implements this leakage check on a simple linear example; it does not separately run it on the wrong pump model. Avoiding leakage does not make an irrelevant predictor useful.
