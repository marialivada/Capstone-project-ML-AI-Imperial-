# Module 13 reflection – Round 2 BBO submission

> **Note:** the Round 2 queries below were not submitted; the portal received my Round 1 points again (see `queries/round2.txt`). These queries were used in Round 3 instead, with Function 6 updated.

Hi everyone,

Here are my Round 2 queries and reflection.

**Round 1 results and Round 2 queries**

| Function | Round 1 result (previous best) | Round 2 query | Focus |
| --- | --- | --- | --- |
| 1 Contamination detection | ≈ 0 (≈ 0) | `0.400000-0.460000` | Explore |
| 2 Noisy ML model | **0.640** (0.611) | `0.700000-0.300000` | Exploit + test |
| 3 Drug discovery | **−0.031** (−0.035) | `0.800000-0.460000-0.049000` | Exploit |
| 4 Warehouse placement | **−1.10** (−4.03) | `0.426376-0.413308-0.363515-0.420486` | Exploit |
| 5 Chemical yield | **2211** (1089) | `0.220000-0.830000-0.999999-0.999999` | Exploit |
| 6 Cake recipe | **−0.642** (−0.714) | `0.453674-0.135852-0.818529-0.922168-0.016680` | Exploit |
| 7 ML hyperparameters | 1.343 (1.365) | `0.000000-0.250000-0.600000-0.218118-0.420428-0.730970` | Test |
| 8 ML model, 8 hyperparameters | **9.91** (9.60) | `0.000000-0.180397-0.163136-0.007488-0.999999-0.527762-0.143978-0.129476` | Exploit |

Bold means a new best: six of eight functions improved.

**1. Main change in strategy**

I now check the model before trusting it. With leave-one-out validation (hiding each point and predicting it), the Gaussian process was accurate for F4, F5 and F8 (R² 0.86 to 0.99), weak for F6, and no better than the average for F1 and F3. Together with the Round 1 results, this set my approach: small steps where the model is reliable and results improved, and information-gathering where it isn't. For F1, a second near-zero reading triggered the switch to exploration I planned last week. For F7, a small drop prompted a test rather than another tweak.

**2. Exploration or exploitation?**

Mostly exploitation, because six functions improved and the model predicts them well. The trade-off is getting stuck on a local peak, which the F4 description warns about, so I kept steps small and used F1, F2 and F7 to learn. F1 goes to a large empty area in the middle; the course hints that one function has two optima, and F1 mentions strong and weak sources. F7's model says x2 and x3 barely matter, so I kept the other inputs at the best point and moved x2 and x3 a lot. If the score holds, that's confirmed. F2 keeps x1 = 0.70 with a third x2 value, testing both x2 and the noise.

![Function 1: Round 2 query in a large empty area in the middle](../plots/f1_map_r2.png)

![Function 2: Round 2 query keeps x1 at 0.70 and tests a new x2](../plots/f2_map_r2.png)

**3. Influence from others**

Classmates' posts pushed me to add validation and to treat some queries as hypothesis tests. Seeing that most people explored in Round 1 also made me keep a few exploratory queries.

**4. Linear regression assumptions**

F1 breaks nearly every assumption: it is zero almost everywhere with narrow spikes, so a linear fit explains nothing (R² 0.02) and the residuals are far from normal. F4 violates linearity differently: its best region is a bowl in the middle, so a line explains 53% of the variation but the GP 98%. F5's outputs span 0.1 to 2,211, so the errors are uneven and fail a normality test. And with 5 features and 21 points, F6's linear fit falls from R² 0.70 to 0.31 under leave-one-out, a sign of overfitting.

**5. Linear regions and decision boundaries**

F8 looks roughly linear (R² 0.90, and 0.83 under leave-one-out). I also labelled the top 25% of outputs as "good" and fitted a logistic regression. It works well for F5 (86% accuracy against 71% for always guessing "not good"), with a clear boundary at high x4 and x3. It helps a little for F7 and F8 but does worse than guessing on F1, F2, F3 and F6. There, the good region is a peak or a band (x1 ≈ 0.7 in F2), and one straight boundary can't enclose it.

**6. Were feature effects useful?**

Yes. Coefficients guided F3 (raise x1, lower x2 and x3), F5 (x3 and x4 dominate, so push them to the edge) and F8 (lower x1, x3 and x7). For F7, the GP's length scales did the same job. Simple models gave me the direction; the GP decided the step size.
