# Module 12 reflection – first BBO submission

Hi everyone,

Here are my Round 1 queries and my answers to this week's three questions.

**My queries this week**

| Function | Query submitted | Approach | Explore / exploit |
| --- | --- | --- | --- |
| 1 (2D) Contamination detection | `0.763000-0.753000` | Short step from the best point, away from the only negative reading | Exploit (cautious) |
| 2 (2D) Noisy ML model | `0.700000-0.520000` | x1 kept near the best; x2 between the top two results, to test whether it matters | Both |
| 3 (3D) Drug discovery | `0.697410-0.583994-0.057595` | Model's best prediction, near my second-best point | Exploit |
| 4 (4D) Warehouse placement | `0.471519-0.411917-0.395878-0.375708` | Short step to the model's predicted best | Exploit |
| 5 (4D) Chemical yield | `0.220000-0.830000-0.970000-0.970000` | Follow the trend: x3 and x4 raised to 0.97 | Exploit |
| 6 (5D) Cake recipe | `0.545000-0.142000-0.790000-0.846000-0.030000` | Halfway towards the model's uncertain top pick | Balanced |
| 7 (6D) ML hyperparameters | `0.003633-0.525611-0.269778-0.211433-0.374318-0.736760` | Small step around the standout best point | Exploit |
| 8 (8D) ML model, 8 hyperparameters | `0.031815-0.163498-0.143668-0.013976-0.808717-0.543232-0.070451-0.070888` | Model's pick, following a strong linear trend | Exploit, some exploration |

**1. What principle did I use to choose each query?**

My main principle was exploitation of high outputs, guided by the model's uncertainty. For each function I fitted a Gaussian process with a Matérn kernel (ν = 2.5), a separate length scale per input and a noise term. I scored 25,000 candidates (20,000 random, 5,000 near the best point) with Expected Improvement (ξ = 0.01), checked for simple trends, then used judgement on each function.

Most of the class explored this round. I leaned the other way on purpose: with 13 rounds ahead, I wanted early gains where the evidence was strong, and I built tests into Functions 2 and 6 so I still learn something.

**F1.** Outputs are almost all zero, but they rise sharply towards (0.73, 0.73), next to the one negative reading. I stepped from the best point, away from that reading.

![Function 1: tested points with their outputs, the best point and my query](../plots/f1_map.png)

**F2.** The two best points share x1 ≈ 0.7 but differ in x2, which the model ignores. My query sits between them to test whether x2 matters. As the function is noisy, one reading won't settle it.

![Function 2: tested points with their outputs, the best point and my query](../plots/f2_map.png)

**F3.** A modest move towards the model's best prediction, where x3 is low.

**F4.** The top points cluster, so I took a short step to the model's predicted best. With many local optima possible, this may not be the global best.

**F5.** It is described as unimodal and outputs climb steeply with x3 and x4, so I followed the trend, stopping short of the edge.

**F6.** The model's top pick is far from the data and very uncertain, so I went only halfway there from the best point.

![Function 6: each tested point as one line, with the best point, the model's top pick and my query](../plots/f6_parallel.png)

**F7.** One point (1.36) is twice the next best, so I refined around it.

**F8.** A linear model explains about 90% of the variation (lower x1, x3 and x7 score higher), and the model's pick follows that trend.

**2. Which functions were most challenging, and what would have helped?**

Function 1, by far. With nearly every output at zero, the model sees a flat surface and its suggestions are close to random. Functions 6 and 8 were hard in a different way: 20 to 40 points don't go far in five or eight dimensions, so the best guesses land far from the data, where the model is least reliable. Knowing how noisy each function is, how many peaks to expect and what a good score looks like would have helped.

**3. How will I adjust my strategy?**

Each week I'll add the new result, refit, and check model accuracy with leave-one-out validation before trusting it. If a query beats the best, I'll keep exploiting nearby with smaller steps. If not, or if uncertainty stays high, I'll explore more. For F1, another zero will push me towards the largest gaps and modelling the log of the output. The course says one function has two optima, and F1 mentions strong and weak sources, so a second source may be hiding there. For F5 and F8 I'll follow the trend towards the boundary while results improve. For the higher-dimensional functions I'll try a trust region that grows or shrinks with success.

I'd be really interested to hear how others approached Function 1!
