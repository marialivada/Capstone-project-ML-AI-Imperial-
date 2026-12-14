# Capstone-project-ML-AI-Imperial-
Black-box optimisation (BBO) capstone for the Imperial College Professional Certificate in Machine Learning and AI.
## 1. Project overview

This challenge is about finding the inputs that maximise eight unknown functions, with one query per function per round. I see what each function returns, but not how it works.

This mirrors real ML work: tuning hyperparameters, drug trials or production processes all involve expensive evaluations. The high-level idea is to build a cheap model of each function from the data so far, then use it to decide where the next expensive query is worth spending.

My research is in mathematical control theory, with applications to dynamical systems, energy systems and wind turbine control. In these areas, each simulation or controller test is costly, and this project gives me hands-on Bayesian optimisation and surrogate modelling to tune models and controllers with far fewer runs.

## 2. Inputs and outputs

**Inputs.** Each query is a vector of 2 to 8 values, each between 0 and 0.999999, written to six decimal places and joined by hyphens.

Example for a 2D function: `0.700000-0.520000`

| Function | Inputs | Starting points | Real-world description |
| --- | --- | --- | --- |
| 1 | 2 | 10 | Contamination source detection |
| 2 | 2 | 10 | Noisy ML model (log-likelihood) |
| 3 | 3 | 15 | Drug discovery (side effects, negated) |
| 4 | 4 | 30 | Warehouse product placement |
| 5 | 4 | 20 | Chemical process yield |
| 6 | 5 | 20 | Cake recipe score |
| 7 | 6 | 30 | ML model, 6 hyperparameters |
| 8 | 8 | 40 | ML model, 8 hyperparameters |

**Outputs.** Each query returns a single number. Higher is always better, but scales differ widely: Function 1 is almost zero everywhere, Function 5 ranges from 0.1 to over 2,200, and Function 6 is negative by design.

Example: Function 2 at `0.700000-0.520000` returned 0.640.

## 3. Challenge objectives

The goal is to **maximise** all eight functions. The main constraints are:

- **Very few queries:** one per function per module, 13 in total (Modules 12 to 24).
- **Delayed feedback:** results arrive only after each round is processed.
- **Unknown structure:** no equations, and some functions have several peaks.
- **Noise:** Functions 2, 3 and 6 return different values for the same input.
- **Sparse data:** 10 to 42 points is very little in 5 to 8 dimensions.

The aim is steady, evidence-based improvement, not a guaranteed global maximum.

## 4. Technical approach

This section is a living record, updated each round.

**Round 1.** I fitted a Gaussian process (GP) to each function (Matérn kernel, one length scale per input, noise term), scored 25,000 candidates with Expected Improvement and adjusted the top choice by judgement. I mainly exploited, stepping towards the best points and following strong trends, with a few built-in tests. Six of eight functions improved.

**Round 2.** My Round 1 points were resubmitted. This became a useful experiment: five functions returned identical values (deterministic) and three did not, which measured their noise. For Function 6, the noise was larger than my Round 1 "improvement".

**Round 3.** I added three checks before choosing points:
- **Leave-one-out validation**, to decide how far to trust each GP. It is accurate for Functions 4, 5 and 8 and unreliable for Functions 1 and 3.
- **Linear and logistic regression**, for interpretable feature effects. They identified which inputs to raise or lower, and that Function 8 is nearly linear.
- **Soft-margin and RBF-kernel SVMs**, classifying high against low outputs. Linear SVMs work where the good region lies on one side of a plane (Functions 5, 7 and 8). The kernel helps where it is curved (Function 4). I use the SVM as a filter on candidate queries, not as the optimiser.

**Exploration and exploitation.** I exploit where the model is validated and results are improving, with small steps or a push to the edge if the trend continues. I explore where the model fails: Function 1 now samples a large empty area. I also use low-cost tests that stay in good regions but change an input the model thinks is irrelevant, so the search can shrink to fewer dimensions.

**What makes it distinctive:** every query answers a clear question, models are validated before being trusted, and noise is measured rather than assumed.

## Repository contents

Code (`bbo_week.py` for the weekly GP analysis, plus regression, SVM and plotting scripts), data (`.npy` files and `new_points.csv` with all results) and weekly reflections.
