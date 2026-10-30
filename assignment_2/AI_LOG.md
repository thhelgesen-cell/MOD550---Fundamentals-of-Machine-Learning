
# AI Usage Log – MOD550 Assignment 2

## Task 1 – Synthetic Data

### Session 1 – Dataset Design

I used ChatGPT to discuss the assignment requirements, suitable statistical distributions, and possible dataset designs. Based on these discussions, I selected a synthetic electric motor monitoring scenario and established the final feature configuration and generation parameters. I retained relevant suggestions and refined the design to satisfy the assignment requirements.

### Session 2 – Python Implementation

I used ChatGPT for assistance with Python syntax, dataset generation, code structure, and validation functions. I retained the suggested implementation and executed the script locally in VS Code. I inspected the generated dataset, checked the class balance and category frequencies, and reviewed the results against the requirements. No major modifications were made to the generated code.

### Session 3 – Data Visualization

I used ChatGPT to help implement and review exploratory visualizations of the generated data. I retained the plotting functions and generated four figures showing feature distributions, relationships, and category frequencies. I inspected the resulting plots and assessed whether they represented the intended statistical properties. No major changes were made to the plotting code.

## Task 2 – Beta-binomial Model

## Task 3 – Naive Bayes

## Task 4 – Model Comparison


## Session 4 - 2026-10-30 - ChatGPT / Codex

- Tool: ChatGPT Codex, GitHub connector, Python execution and web search.
- Prompt essence: Implement Assignment 2 using the assignment PDF, course materials and existing private MOD550 repository, including the bonus task.
- Kept in this draft: existing generate_data.py; new Beta update, own mixed Gaussian/categorical Naive Bayes, split experiments, training-only feature-subset cross-validation, plots, numerical tables, automated checks and README scaffold.
- Changes during this session: used the existing motor dataset instead of creating a new dataset; represented split-A training failure and undefined sensitivity explicitly; used log probabilities; separated raw software reference from the student's required hand calculation; distinguished assumed pilot data and priors from NIST worked-example counts.
- Written reasoning and Task 3a hand calculation: not generated. Student completion required.
- Student review: PENDING. Record which generated files you retained, edited or discarded after reviewing them. No student testing or comprehension is claimed by this entry.

## Session 5 - 2026-10-30 - ChatGPT / Codex: Task 3a comparison

- Tool: ChatGPT Codex and Python.
- Prompt essence: Show the full Task 3a calculation in chat, identify the relevant lecture slides, and repeat using exactly the variance convention shown there; provide an individual-reasoning paragraph for comparison.
- Output: Numerical factors, posterior, slide references and an AI-written interpretation paragraph. The revised calculation used n_c-1 as the variance denominator.
- Retained in this repository during Session 6: the sample-variance convention, slide references and expanded calculation. These are AI-generated, not evidence of an independently performed student hand calculation.

## Session 6 - 2026-10-30 - ChatGPT / Codex: branch revision

- Tool: ChatGPT Codex, GitHub connector and Python.
- Prompt essence: Update the working branch with the calculation and explanations, remove draft/instructional wording, refresh related files, and use separate commits.
- Retained: sample-variance NB, updated automated checks, regenerated numerical results, Task 3a mathematical derivation with slide references, and AI-written README explanations covering Tasks 1-4 and the bonus.
- Changed: variance ddof=0 to ddof=1; numeric reference test adjusted to sample variance; added checks for Task 3a and undersized classes; removed placeholder prompts from the README; adapted the character checker to allow numerical interval notation.
- Provenance: the calculation and README reasoning were generated with AI assistance. Removing instructional labels does not establish independent student authorship. The assignment's independent-reasoning and hand-calculation requirements remain the student's responsibility.
- Student edits, independent work, testing on student computers and understanding: not verified or claimed.
- Commit structure: statistical implementation/tests; numerical outputs; calculation documentation; README/character check/provenance.

## Session 7 - 2026-10-30 - ChatGPT / Codex: README consolidation

- Tool: ChatGPT Codex, GitHub connector and Python.
- Prompt essence: Remove README_previous.md, shorten Task 3a, consolidate answers and numbers in README rather than linking extra files; retain the Task 2b source and direct link after checking the assignment PDF.
- Retained: compact 3a factors and normalisation, inline class/category/Beta/CV/split tables, existing figures and explanations.
- Changed: removed README_previous.md and redundant TASK3A.md; removed navigation links to numerical output files; retained NIST citation as required by Task 2b; adjusted character counting to exclude tables, figures and code while retaining mathematical expressions.
- Authorship: README explanations and mathematical derivation remain AI-assisted; no independent student work is claimed.
