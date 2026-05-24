# Risk Probability Analysis

**Author:** Zahir Zahoor Mir
**Language:** Python 3 (no external libraries)

A command-line tool that identifies risk factors in a dataset and computes the probability of risky outcomes using core probability theory concepts.

---

## Development Log

**Day 1 — Problem Understanding & Dataset Design**
Studied the problem domain (health/project risk assessment). Decided on 6 meaningful features: age, BMI, smoker status, exercise days, stress level, and prior incidents. Wrote the `generate_dataset()` function to synthesise 500 realistic records using a logistic-style scoring model with controlled noise.

**Day 2 — Core Probability Functions**
Implemented the foundational probability utilities from scratch:
- `marginal_probability()` — P(A)
- `conditional_probability()` — P(A|B)
- `joint_probability()` — P(A∩B)
- `bayes_posterior()` — Bayes' theorem
- `entropy()` — Shannon entropy for measuring risk spread

**Day 3 — Risk Factor Analysis**
Built the `risk_factor_report()` function. Binned numeric features into quartiles and computed conditional risk probabilities for each bin. Added Shannon entropy per feature to quantify how evenly risk is distributed across quartile groups.

**Day 4 — Monte Carlo Simulation & Naïve Bayes Classifier**
Wrote the `monte_carlo_risk()` bootstrap simulator (10,000 trials) to estimate mean risk probability and a 95% confidence interval. Then built `NaiveBayesRiskClassifier` from scratch using Gaussian likelihood for continuous features and Bernoulli for binary ones. Evaluated on an 80/20 train-test split.

**Day 5 — High-Risk Profiling & Final Report**
Added `high_risk_profiles()` to surface the top 5 riskiest individuals ranked by Naïve Bayes posterior probability. Assembled the full `main()` report with ASCII bar charts, a CI visualisation, and a summary of all probability theory concepts applied. Tested the entire pipeline end to end.

---

## How to Run

```bash
python risk_analyzer.py
```

No installs required. Python 3.8+ is sufficient.

---

## Probability Concepts Covered

- Marginal & Joint Probability
- Conditional Probability
- Bayes' Theorem
- Shannon Entropy
- Monte Carlo Simulation (Bootstrap)
- Naïve Bayes Classification
- Law of Total Probability
