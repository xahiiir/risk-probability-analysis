# Risk Probability Analysis

**Author:** Zahir Zahoor Mir
**Language:** Python 3 (no external libraries)

A command-line tool that identifies risk factors in a dataset and computes the probability of risky outcomes using core probability theory concepts.

---

## Development Log

**Day 1 — 1 May — Problem Understanding**
Studied the problem domain covering health and project risk assessment. Reviewed core probability theory concepts needed for the project including marginal, conditional, and joint probability.

**Day 2 — 2 May — Project Scoping**
Researched real-world risk factors across health, finance, and project management domains. Defined the project scope, selected 6 risk features, and documented objectives.

**Day 3 — 3 May — Dataset Schema Design**
Designed the synthetic dataset structure with 6 features: age, BMI, smoker status, exercise days, stress level, and prior incidents. Planned a logistic-style scoring model for ground truth.

**Day 4 — 4 May — Dataset Generation**
Implemented `generate_dataset()` using a weighted risk formula with Gaussian noise. Generated 500 records with a realistic ~55% risky outcome distribution.

**Day 5 — 5 May — Dataset Validation**
Validated feature distributions and value ranges. Confirmed dataset output was balanced and representative before moving to probability functions.

**Day 6 — 6 May — Marginal & Joint Probability**
Implemented `marginal_probability()` and `joint_probability()` functions. Tested P(risky outcome) and P(smoker ∩ risky) against expected values.

**Day 7 — 7 May — Conditional Probability**
Implemented `conditional_probability()` and verified results. Computed P(risk | smoker) vs P(risk | non-smoker) to confirm smoking as a dominant factor.

**Day 8 — 8 May — Bayes' Theorem**
Implemented `bayes_posterior()` applying Bayes' theorem. Used the smoker/risk scenario as a concrete example: P(smoker | risk) computed from prior, likelihood, and evidence.

**Day 9 — 9 May — Shannon Entropy**
Implemented the `entropy()` function to measure risk uncertainty across quartile bins. Higher entropy means risk is more evenly spread across a feature's range.

**Day 10 — 10 May — Feature Binning**
Built `bin_feature()` to divide continuous numeric features into 4 equal-width quartiles, enabling per-quartile conditional probability analysis.

**Day 11 — 11 May — Risk Factor Report**
Built `risk_factor_report()` computing conditional risk probabilities for each feature across its quartile bins, including entropy per feature.

**Day 12 — 12 May — Bayesian Lift**
Computed Bayesian lift for the smoker feature. Confirmed a 2.5× relative risk increase, making smoking the single most influential risk factor in the dataset.

**Day 13 — 13 May — Stress & Incidents Analysis**
Analysed stress level and prior incidents quartile breakdowns. Confirmed both features show a clear monotonic increase in risk probability from Q1 to Q4.

**Day 14 — 14 May — Monte Carlo Simulation Design**
Designed the bootstrap simulation approach. Planned 10,000 resampling trials with replacement to estimate the distribution of overall risk probability.

**Day 15 — 15 May — Monte Carlo Implementation**
Implemented `monte_carlo_risk()`. Computed mean risk probability, standard deviation, and 95% confidence interval from bootstrap results.

**Day 16 — 16 May — CI Visualisation**
Added an ASCII confidence interval visualiser to the terminal output showing lower bound, mean, and upper bound on a 0–100% scale for intuitive reading.

**Day 17 — 17 May — Naïve Bayes Architecture**
Designed the `NaiveBayesRiskClassifier` class architecture. Chose Gaussian likelihood for continuous features and Bernoulli for the binary smoker feature.

**Day 18 — 18 May — Naïve Bayes Training**
Implemented `fit()` and `predict_proba()` methods from scratch. Used log-probabilities throughout to prevent numerical underflow with many features.

**Day 19 — 19 May — Classifier Evaluation**
Implemented `evaluate()` computing accuracy, precision, recall, F1 score, and confusion matrix on an 80/20 train-test split. Achieved F1 score of 0.90.

**Day 20 — 20 May — Risk Profiling**
Built `risk_index()` composite scorer and `high_risk_profiles()` to surface the top-N highest risk individuals ranked by Naïve Bayes posterior probability.

**Day 21 — 21 May — Final Report Assembly**
Assembled the full `main()` report with all 7 analytical sections, ASCII bar charts for feature probabilities, and a probability theory concepts summary.

**Day 22 — 22 May — Testing & Debugging**
Ran full end-to-end pipeline tests. Fixed edge case in Gaussian PDF where zero standard deviation caused division errors. Verified all outputs were consistent.

**Day 23 — 23 May — Documentation**
Wrote `README.md` with development log, usage instructions, and probability concepts covered. Kept documentation minimal and clear for academic submission.

**Day 24 — 24 May — GitHub Setup & Push**
Initialised local Git repository, created remote GitHub repository, configured Personal Access Token authentication, and pushed all project files successfully.

**Day 25 — 25 May — Final Review & Submission**
Conducted final review of all code, documentation, and GitHub repository. Verified everything was public, complete, and correctly attributed before submitting.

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
