# Module 14 reflection – Round 3 BBO submission

Hi everyone,

Here are my Round 3 queries and reflection.

**What Round 2 showed**

My Round 2 results came back for my Round 1 points again, so every function was queried twice at the same input. It turned into a useful experiment: five functions returned exactly the same value, but three did not.

| Function | Round 1 → Round 2 (same input) | Round 3 query | Focus |
| --- | --- | --- | --- |
| 1 Contamination detection | ≈ 0 → ≈ 0 | `0.400000-0.460000` | Explore a large empty area |
| 2 Noisy ML model | 0.640 → **0.580** | `0.700000-0.300000` | Test: is x2 irrelevant? |
| 3 Drug discovery | −0.0307 → **−0.0254** | `0.800000-0.460000-0.049000` | Exploit along the trend |
| 4 Warehouse placement | −1.10 → −1.10 | `0.426376-0.413308-0.363515-0.420486` | Exploit, small step |
| 5 Chemical yield | 2211 → 2211 | `0.220000-0.830000-0.999999-0.999999` | Exploit to the edge |
| 6 Cake recipe | −0.642 → **−0.513** | `0.647200-0.166984-0.873246-0.988114-0.000000` | Exploit, bigger step |
| 7 ML hyperparameters | 1.343 → 1.343 | `0.000000-0.250000-0.600000-0.218118-0.420428-0.730970` | Test: are x2, x3 irrelevant? |
| 8 ML model, 8 hyperparameters | 9.91 → 9.91 | `0.000000-0.180397-0.163136-0.007488-0.999999-0.527762-0.143978-0.129476` | Exploit along the trend |

Bold marks a changed value. Functions 2, 3 and 6 are noisy; the rest are deterministic.

**1. How has my strategy changed?**

The biggest change is that I now treat noise explicitly. The repeats gave me direct estimates: about ±0.03 for F2, ±0.004 for F3 and ±0.07 for F6. For F6 this matters most: my Round 1 "improvement" of 0.07 was smaller than the 0.13 gap between two readings of the same recipe, so it may not have been real.

I rely more on model predictions where they have earned it. Leave-one-out validation (with repeated points averaged, so a point's twin can't give the answer away) shows the Gaussian process is accurate for F4, F5 and F8 (R² 0.86 to 0.98), weak for F2 and F6, and worse than the average for F1 and F3. Where the model is weak, I still use heuristics: filling the largest gap for F1 and designed tests for F2 and F7.

The GP's hyperparameters (one length scale per input plus a noise term) are tuned automatically each round by maximising the marginal likelihood. My own choices are the heuristics on top: how far to step, and when to test instead of exploit.

**2. Balancing exploration and exploitation**

Exploitation dominates for the deterministic, well-modelled functions (F4, F5, F8), with small steps for F4 and a push to the edge for F5, where the yield keeps rising. For F6, I took a bigger step along the trend (higher x3 and x4, lower x5) so that any real change stands out above the noise. F1 still gets exploration, and F2 and F7 get tests that cost little: they stay in good regions but change an input the model thinks is irrelevant. If the score holds, I can ignore that input and search fewer dimensions.

**3. How would SVMs change my approach?**

I labelled the top 25% of each function's outputs as "good" and trained soft-margin SVMs, scoring them with leave-one-out against always guessing "not good".

- **Linear SVM:** beats that baseline for F5 (86% against 71%), F7 (81% against 74%) and F8 (78% against 73%), where the good region sits on one side of a plane.
- **Kernel (RBF) SVM:** helps where the surface is curved. F4's best region is a bowl, and the RBF SVM reaches 84% against 77% for the linear one. It also lifts F6 from 38% to the 71% baseline. But it overfits elsewhere: on F7, tuning C and gamma dropped accuracy to 65%.
- **Small data:** with only three "good" points out of 11, both SVMs fail on F1 and F2 (see chart).

![Function 2: where a linear and an RBF kernel SVM predict 'good', with the Round 3 query](../plots/f2_svm_r3.png)

A useful practical check: all my Round 3 queries for F5 to F8 fall in the region both SVMs call "good". For F4, only the kernel SVM agrees, which fits the bowl shape. An SVM says where "good" is, not where the maximum is, so I see it as a filter alongside the GP rather than a replacement.

**4. Limitations as data grows**

Overfitting is visible. The F1 model shrinks one length scale to 0.03, fitting a spike to every point. For F3, the differences between points are close to the noise level, so the model chases noise and does worse than the mean. In higher dimensions, linear regression overfits: F7's leave-one-out R² is 0.05.

Several inputs now look irrelevant, because the GP pushes their length scales to the upper limit: x2 for F2, x1 for F3, x1 and x2 for F5, x2 and x3 for F7, and x5 and x8 for F8. My F2 and F7 queries test this directly.

**5. Thinking like a data scientist**

The black box forces habits I want to keep: validate a model before trusting it, measure noise before celebrating an improvement, and treat each expensive query as an experiment with a clear question. Repeating a measurement taught me more than many new points would have. The same applies in my own work on energy-system optimisation, where models are always incomplete and data costs time and money.
