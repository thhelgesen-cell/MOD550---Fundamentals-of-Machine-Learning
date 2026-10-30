# MOD550 Assignment 2: Bayesian Thinking and Classification

## Run

```bash
python -m pip install -r requirements.txt
python experiments.py
python -m unittest discover -s tests -v
```

## Thor Helge Helgesen

<!-- BEGIN INDIVIDUAL -->
### Task 1: Synthetic data

Motor monitoring: 1,200 observations, seed 12; y=0 normal, y=1 abnormal. f1 is temperature, f2 a signed operating deviation, f3/f4 centred vibration channels, and cat a controller profile.

| Feature | Class 0 | Class 1 |
|---|---|---|
| f1 | N(50,36) | N(57,36) |
| f2 | N(0,1) | Equal mixture N(-4,1) / N(4,1) |
| f3, f4 marginals | N(0,1) | N(0,1) |
| Probability of matching signs | 0.10 | 0.90 |

| Class | Count | Percentage |
|---|---:|---:|
| 0 | 900 | 75% |
| 1 | 300 | 25% |

| cat | Class 0 | Class 1 |
|---|---:|---:|
| A | 380 | 3 |
| B | 260 | 33 |
| C | 173 | 109 |
| D | 87 | 155 |

![f1 and f2](figures/f1_f2_distributions.png)
![f3 and f4](figures/f3_f4_scatter.png)
![f3 and f4 marginals](figures/f3_f4_marginals.png)
![Categories](figures/category_counts.png)

### Task 2a: Beta-binomial update

$$
(\alpha',\beta')=(\alpha+k,\beta+n-k),\qquad
E[p]=\frac{\alpha'}{\alpha'+\beta'},\qquad
\operatorname{mode}(p)=\frac{\alpha'-1}{\alpha'+\beta'-2}\quad(\alpha',\beta'>1).
$$

| case | distribution | alpha | beta | mean | mode | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| prior_dominant | prior | 20 | 180 | 0.100000 | 0.09595959595959595 | 0.062477 | 0.145082 |
| prior_dominant | posterior | 21 | 184 | 0.102439 | 0.09852216748768473 | 0.064860 | 0.147349 |
| likelihood_dominant | prior | 1 | 1 | 0.500000 | all points in [0,1] | 0.025000 | 0.975000 |
| likelihood_dominant | posterior | 27 | 175 | 0.133663 | 0.13 | 0.090425 | 0.183763 |

### Task 2b: Prior versus likelihood

For the hypothetical pilot (1/5 defects), the strong prior shifts only from mean 0.10 to 0.1024. For 26/200 defects, the weak prior gives mean 0.1337, near 0.13: data dominate. Posterior 95% interval widths are 0.0825 and 0.0933; prior widths are 0.0826 and 0.95.

Source: [NIST/SEMATECH e-Handbook, section 7.2.4: Does the proportion of defectives meet requirements?](https://www.itl.nist.gov/div898/handbook/prc/section2/prc24.htm). Counts 26/200 are from its worked example; pilot counts and priors are assumed.

![Prior, unit-area likelihood and posterior](figures/beta_cases.png)

### Task 3: Naive Bayes

Gaussian likelihoods suit f1 and simplify estimation. Classwise normality and conditional independence are assumed, but violated by f2 and f3/f4. Variance: n_c-1.

### Task 3a: Calculation

Test row 1143: f1=57.0681539668, cat=B. Stratified 80/20 split, seed 12; alpha=1, four levels.

| Factor | Class 0 | Class 1 |
|---|---:|---:|
| Training count | 720 | 240 |
| Prior | 720/960 = 0.75 | 240/960 = 0.25 |
| Mean of f1 | 50.2022778336 | 56.7986993530 |
| Sample variance of f1 | 27034.8629925750/719 = 37.6006439396 | 9174.6091622587/239 = 38.3874860346 |
| p(f1 given class) | 0.03475946117789102 | 0.06432866216271015 |
| P(cat=B given class) | (211+1)/(720+4) = 0.292817679558011 | (30+1)/(240+4) = 0.12704918032786885 |

$$
p(f1\mid c)=\frac{\exp[-(57.0681539668-\mu_c)^2/(2s_c^2)]}{\sqrt{2\pi s_c^2}}
$$

$$
w_0=0.75(0.03475946117789102)(0.292817679558011)=0.007633638573597612
$$

$$
w_1=0.25(0.06432866216271015)(0.12704918032786885)=0.002043225949840179
$$

$$
P(y=1\mid f1,B)=\frac{w_1}{w_0+w_1}
=\frac{0.002043225949840179}{0.00967686452343779}
=0.21114545366336337.
$$

Function: 0.2111454536633634; predicted class 0. Its prior and category likelihood outweigh f1.

### Task 3b: Smoothing

Only in this experiment, class-1 category-A training rows 1067 and 648 are removed. Test row 269:

| Alpha | P(y=1 given x) |
|---|---:|
| 0 | 0 |
| 1 | 0.00009394200429784557 |

Without smoothing, the zero category likelihood vetoes class 1. Add-one smoothing prevents this, at the cost of shifting all category estimates towards uniformity.

### Task 3c: Feature selection

Positive-class F1 balances precision and recall. Eight manual subsets use fivefold stratified training-CV. f1+f2 wins (0.9469); f3+f4 scores 0 because NB ignores their sign relationship.

| features | mean | std |
| --- | --- | --- |
| f1+f2 | 0.946875 | 0.011557 |
| f2 | 0.939759 | 0.010927 |
| f1+f2+f3+f4+cat | 0.934489 | 0.010441 |
| f1+f2+cat | 0.934460 | 0.014613 |
| f1+cat | 0.681809 | 0.068744 |
| cat | 0.572005 | 0.064019 |
| f1 | 0.411107 | 0.068659 |
| f3+f4 | 0.000000 | 0.000000 |

### Task 4a: Train/test splits

Tree: max_depth=6, min_samples_leaf=5; training-only one-hot encoding. B/C: 80/20, seeds 12/23/34/45/56. N/A: failure or undefined.

| Split | Seed | Model | Train n | Train y=1 | Train y=1 % | Test n | Test y=1 | Test y=1 % | Error rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 12 | Naive Bayes | 300 | 300 | 100.000000 | 900 | 0 | 0.000000 | N/A |
| A | 12 | Decision tree | 300 | 300 | 100.000000 | 900 | 0 | 0.000000 | 1.000000 |
| B | 12 | Naive Bayes | 960 | 246 | 25.625000 | 240 | 54 | 22.500000 | 0.045833 |
| B | 12 | Decision tree | 960 | 246 | 25.625000 | 240 | 54 | 22.500000 | 0.033333 |
| B | 23 | Naive Bayes | 960 | 240 | 25.000000 | 240 | 60 | 25.000000 | 0.037500 |
| B | 23 | Decision tree | 960 | 240 | 25.000000 | 240 | 60 | 25.000000 | 0.025000 |
| B | 34 | Naive Bayes | 960 | 240 | 25.000000 | 240 | 60 | 25.000000 | 0.033333 |
| B | 34 | Decision tree | 960 | 240 | 25.000000 | 240 | 60 | 25.000000 | 0.012500 |
| B | 45 | Naive Bayes | 960 | 236 | 24.583333 | 240 | 64 | 26.666667 | 0.037500 |
| B | 45 | Decision tree | 960 | 236 | 24.583333 | 240 | 64 | 26.666667 | 0.033333 |
| B | 56 | Naive Bayes | 960 | 241 | 25.104167 | 240 | 59 | 24.583333 | 0.033333 |
| B | 56 | Decision tree | 960 | 241 | 25.104167 | 240 | 59 | 24.583333 | 0.045833 |
| C | 12 | Naive Bayes | 960 | 240 | 25.000000 | 240 | 60 | 25.000000 | 0.041667 |
| C | 12 | Decision tree | 960 | 240 | 25.000000 | 240 | 60 | 25.000000 | 0.041667 |
| C | 23 | Naive Bayes | 960 | 240 | 25.000000 | 240 | 60 | 25.000000 | 0.041667 |
| C | 23 | Decision tree | 960 | 240 | 25.000000 | 240 | 60 | 25.000000 | 0.029167 |
| C | 34 | Naive Bayes | 960 | 240 | 25.000000 | 240 | 60 | 25.000000 | 0.041667 |
| C | 34 | Decision tree | 960 | 240 | 25.000000 | 240 | 60 | 25.000000 | 0.020833 |
| C | 45 | Naive Bayes | 960 | 240 | 25.000000 | 240 | 60 | 25.000000 | 0.075000 |
| C | 45 | Decision tree | 960 | 240 | 25.000000 | 240 | 60 | 25.000000 | 0.033333 |
| C | 56 | Naive Bayes | 960 | 240 | 25.000000 | 240 | 60 | 25.000000 | 0.033333 |
| C | 56 | Decision tree | 960 | 240 | 25.000000 | 240 | 60 | 25.000000 | 0.033333 |

| Split A model | Outcome | Warnings |
|---|---|---|
| Naive Bayes | ValueError: NaiveBayes requires both classes in training | None |
| Decision tree | All predictions are 1; error rate 1.0; sensitivity undefined because test has no positives | None |

![Sensitivity: means, min-max ranges and individual seeds](figures/sensitivity.png)

### Task 4b: Interpretation

Split A contains only positives in training and negatives in testing, explaining NB's error and the tree's 100% test error. Error-rate SD for B versus C is 0.0051 versus 0.0162 for NB and 0.0123 versus 0.0076 for the tree: stratification does not always reduce variability. Predicting only 0 gives 75% accuracy but zero sensitivity. On C, tree error is 3.17% versus NB's 4.67%, but NB sensitivity is higher (96.33% versus 93%). The tree can split f2's modes and exploit f3/f4 jointly; training-CV tree F1 rises from 0.6255 with f1+cat to 0.9334 with f2 added, then 0.9376 with all features.
<!-- END INDIVIDUAL -->
