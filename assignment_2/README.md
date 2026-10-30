# MOD550 Assignment 2

Status: code and generated results; individual reasoning and handwritten Task 3a remain to be completed by the student.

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
| NB | Own implementation, Gaussian numeric densities; MLE variance (ddof=0); variance floor 1e-9 |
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

[Software reference for the student's independent hand calculation](results/task3a_software_reference.json)

Fill in your own paper calculation for the selected test row, using only f1 and cat.
The software reference contains fitted parameters and a software probability, not a completed hand calculation.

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
[Write your own explanations here, maximum 3,000 characters including spaces across all tasks.]

[Task 1: Your real-world feature story.]
[Task 2: Your comparison of priors, likelihoods and credible intervals.]
[Task 3: Your numeric-likelihood choice, motivation and assumptions; your own smoothing interpretation; your bonus metric and conclusion.]
[Task 3a: Link your own handwritten calculation and comparison with the software value.]
[Task 4: Your answers to all four interpretation questions.]
<!-- END INDIVIDUAL -->

## Before submission

- Complete the individual section and handwritten calculation yourself, without AI.
- Check the 3,000-character limit (including any separate individual prose).
- Review each line of code and update AI_LOG.md with what you actually retained or changed.
- Verify a fresh clone on each group member's computer.
- Aurefpe write access was verified on 2026-10-30.
- The original README has been preserved as README_previous.md for review; it is not included in the individual section above.
