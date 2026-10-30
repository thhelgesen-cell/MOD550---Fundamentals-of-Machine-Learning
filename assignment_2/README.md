# MOD550 Assignment 2

Synthetic motor monitoring, Bayesian updating and classification experiments.

## Run

Python 3.11 or newer. From this folder:

```bash
python -m pip install -r requirements.txt
python experiments.py
python -m unittest discover -s tests -v
```

Run `python check_reasoning.py` after filling the individual section.
The experiment regenerates the dataset, all figures and numerical tables.
Row IDs in results refer to zero-based rows of `data/motor_data.csv`.

## Implementation settings

| Item | Value |
|---|---|
| Dataset | Existing synthetic electric-motor measurements; 1,200 rows; seed 12 |
| Positive class | Abnormal motor state; 300 rows (25%) |
| f1 | N(50,36) for y=0; N(57,36) for y=1 |
| f2 | N(0,1) for y=0; equal mixture N(-4,1) / N(4,1) for y=1 |
| f3, f4 marginals | N(0,1) in each class |
| Sign agreement | Probability 0.1 for y=0; 0.9 for y=1 |
| cat | Four controller profiles A/B/C/D; exactly 3 class-1 A rows |
| NB | Own implementation, Gaussian numeric densities; sample variance (ddof=1), following Gaussian slides PDF page 7; variance floor 1e-9 |
| Categorical smoothing | Additive alpha=1 with four known levels; alpha=0 in stress test |
| Tree | sklearn DecisionTreeClassifier; max_depth=6; min_samples_leaf=5; training-only one-hot encoder |
| Split A | All 300 positive rows in training; all 900 negative rows in test |
| Splits B/C | 80/20; seeds 12,23,34,45,56; unstratified/stratified respectively |
| Bonus | Eight manually specified subsets; five stratified training-only folds; positive-class F1 |
| Sensitivity chart spread | Minimum to maximum across five seeds; black dots are individual seeds |
| Model failure / undefined metric | Blank CSV field (NaN); full status in split_metrics.csv |

## Task 1

[Class balance](data/class_balance.csv) · [Category counts](data/category_counts.csv) · [Dataset](data/motor_data.csv)

![f1 and f2](figures/f1_f2_distributions.png)
![f3/f4 joint observations](figures/f3_f4_scatter.png)
![f3/f4 marginal distributions](figures/f3_f4_marginals.png)
![Category counts](figures/category_counts.png)

## Task 2

[Prior and posterior means, modes and equal-tailed 95% intervals](results/beta_summary.csv)

| Case | Context | Prior | k | n | Provenance |
|---|---|---|---:|---:|---|
| prior_dominant | Pilot wafer-defect inspection | Beta(20,180) | 1 | 5 | Hypothetical pilot counts and assumed prior, inspired by NIST manufacturing example |
| likelihood_dominant | Wafer-defect inspection | Beta(1,1) | 26 | 200 | Counts from NIST worked example; prior assumed for this experiment |

Source: [NIST: Does the proportion of defectives meet requirements?](https://www.itl.nist.gov/div898/handbook/prc/section2/prc24.htm), accessed 2026-10-30.
The source is a worked example, not a claimed new empirical dataset.
Likelihood curves are normalized to unit area over p for visual comparison.
The displayed x-axis is restricted to [0,0.5]; calculations use the full [0,1] domain.

![Beta cases](figures/beta_cases.png)

## Task 3

[Task 3a: full calculation with slide references](TASK3A.md) · [Fitted parameters and function output](results/task3a_software_reference.json)

[Smoothing experiment and removed training-row IDs](results/smoothing.csv)

[Bonus candidate means and spreads](results/feature_cv_summary.csv) · [All folds](results/feature_cv_folds.csv)

## Task 4

[Every split/seed/model, class counts, errors, confusion counts and statuses](results/split_metrics.csv)

[Means, sample standard deviations, minima and maxima](results/split_summary.csv)

[Training-only feature ablation](results/ablation_cv.csv)

![Sensitivity](figures/sensitivity.png)

[Rendered numerical tables](RESULTS.md)

## Individual reasoning: Thor Helge Helgesen

<!-- BEGIN INDIVIDUAL -->
Task 1: The synthetic experiment represents an electric motor: f1 is a temperature reading, f2 a signed operating deviation, f3/f4 two centred vibration channels, and cat a controller profile. Of 1,200 observations, 300 are abnormal; profile A occurs 380 times in class 0 and 3 times in class 1.

Task 2: The strong prior dominates the hypothetical pilot: Beta(20,180) has mean 0.10, and 1 defect in 5 inspections moves it only to 0.1024. Its 95% interval changes from [0.0625,0.1451] to [0.0649,0.1473]. For NIST's 26 defects in 200 wafers, the uniform prior gives posterior mean 0.1337, near the observed 0.13; its interval contracts from [0.025,0.975] to [0.0904,0.1838]. The data-to-prior weight differs strongly between cases; the assumed priors are illustrative.

Task 3: Gaussian numeric likelihoods give a simple model consistent with f1. They assume a Gaussian distribution per feature per class and conditional independence. The class-1 f2 mixture and the f3/f4 dependence violate these assumptions. Task 3a gives 0.21114545, matching the function: although f1 favours class 1, the class-0 prior and category-B likelihood outweigh it.

Task 3b: Removing class-1 category-A training rows 1067 and 648 changes only the stress-test training set. For test row 269, the class-1 posterior is 0 without smoothing and 0.00009394 with alpha=1. Add-one smoothing prevents an unseen category from vetoing a class, but shifts every category estimate towards uniformity and can bias well-supported frequencies.

Task 3c: Positive-class F1 balances precision and recall for the minority class. Among eight manually specified candidates, f1+f2 has the highest fivefold training-CV mean F1, 0.9469, versus 0.9345 for all features. Extra features do not necessarily help this model; f3+f4 alone scores 0 because their informative relationship is excluded by conditional independence.

Task 4: Split A gives NB a one-class training error. The tree predicts class 1 throughout and has 100% test error; sensitivity is undefined because the test set has no positives. Across seeds, error-rate SD for B versus C is 0.0051 versus 0.0162 for NB and 0.0123 versus 0.0076 for the tree: stratification does not reduce every metric's variability. Always predicting 0 already gives 75% accuracy but zero sensitivity. On C, the tree has lower mean error, 3.17% versus 4.67%, whereas NB has higher sensitivity, 96.33% versus 93.00%. The tree can separate f2's modes and use f3/f4 jointly. Training-CV ablation raises tree F1 from 0.6255 with f1+cat to 0.9334 after adding f2, then 0.9376 with all features; this suggests f2 supplies most of that gain.
<!-- END INDIVIDUAL -->

## Validation and reproducibility

- Seven automated statistical and edge-case checks: `python -m unittest discover -s tests -v`.
- The Task 3a regression check verifies sample variances and the posterior for row 1143.
- Numeric-only NB probabilities are checked against GaussianNB with its MLE variances converted to sample variances.
- Data and numerical outputs are reproducible with the listed seeds.
- Character counter: `python check_reasoning.py`. Additional individual prose outside the marked section must also be included in the assignment's limit; tables, figures and code are excluded.
- Local testing on each group member's computer remains a separate check.
- Aurefpe write access verified on 2026-10-30.
- AI assistance and authorship provenance are documented in [AI_LOG.md](AI_LOG.md).
