"""
Risk Probability Analysis System
Author: Zahir Zahoor Mir
Project: Risk Probability Analysis
Description: Identifies risk factors in a dataset and computes the probability
             of risky outcomes using core probability theory concepts.
"""

import json
import math
import random
from collections import Counter, defaultdict
from typing import Any

# ── Synthetic Dataset ──────────────────────────────────────────────────────────

def generate_dataset(n: int = 500, seed: int = 42) -> list[dict]:
    """
    Generate a synthetic patient/project risk dataset.
    Fields: age, bmi, smoker, exercise_days, stress_level, prior_incidents, outcome
    """
    random.seed(seed)
    data = []
    for _ in range(n):
        age            = random.randint(18, 80)
        bmi            = round(random.gauss(26, 5), 1)
        bmi            = max(15.0, min(50.0, bmi))
        smoker         = random.random() < 0.30
        exercise_days  = random.randint(0, 7)
        stress_level   = random.randint(1, 10)
        prior_incidents = random.randint(0, 4)

        # Risk score (ground truth logistic-like model)
        score = (
            (age / 80) * 0.25
            + (bmi / 50) * 0.15
            + (1 if smoker else 0) * 0.25
            + ((7 - exercise_days) / 7) * 0.10
            + (stress_level / 10) * 0.15
            + (prior_incidents / 4) * 0.10
        )
        # Add noise
        score += random.gauss(0, 0.07)
        outcome = score > 0.45   # risky outcome

        data.append({
            "age":              age,
            "bmi":              bmi,
            "smoker":           smoker,
            "exercise_days":    exercise_days,
            "stress_level":     stress_level,
            "prior_incidents":  prior_incidents,
            "outcome":          outcome,
        })
    return data


# ── Core Probability Utilities ─────────────────────────────────────────────────

def marginal_probability(data: list[dict], feature: str, value: Any) -> float:
    """P(feature = value)"""
    count = sum(1 for row in data if row[feature] == value)
    return count / len(data)

def conditional_probability(data: list[dict],
                            target: str, target_val: Any,
                            given: str, given_val: Any) -> float:
    """P(target = target_val | given = given_val)"""
    subset = [row for row in data if row[given] == given_val]
    if not subset:
        return 0.0
    return sum(1 for row in subset if row[target] == target_val) / len(subset)

def bayes_posterior(prior: float, likelihood: float, evidence: float) -> float:
    """Bayes' Theorem: P(H|E) = P(E|H) * P(H) / P(E)"""
    if evidence == 0:
        return 0.0
    return (likelihood * prior) / evidence

def joint_probability(data: list[dict],
                      conditions: dict[str, Any]) -> float:
    """P(A ∩ B ∩ ...) — joint probability of multiple features."""
    count = sum(1 for row in data
                if all(row[k] == v for k, v in conditions.items()))
    return count / len(data)

def entropy(probabilities: list[float]) -> float:
    """Shannon entropy H = -Σ p·log₂(p)"""
    return -sum(p * math.log2(p) for p in probabilities if p > 0)

def risk_index(row: dict) -> float:
    """Composite risk score [0,1] for a single record."""
    return (
        (row["age"] / 80) * 0.25
        + (row["bmi"] / 50) * 0.15
        + (1 if row["smoker"] else 0) * 0.25
        + ((7 - row["exercise_days"]) / 7) * 0.10
        + (row["stress_level"] / 10) * 0.15
        + (row["prior_incidents"] / 4) * 0.10
    )


# ── Risk Factor Analysis ───────────────────────────────────────────────────────

def bin_feature(data: list[dict], feature: str, bins: int = 4) -> list[dict]:
    """Add a binned version of a numeric feature."""
    values = [row[feature] for row in data]
    lo, hi = min(values), max(values)
    width = (hi - lo) / bins
    result = []
    for row in data:
        b = min(int((row[feature] - lo) / width), bins - 1)
        result.append({**row, f"{feature}_bin": b})
    return result

def risk_factor_report(data: list[dict]) -> dict:
    """Compute per-feature conditional risk probabilities."""
    report = {}
    p_risky = marginal_probability(data, "outcome", True)

    binary_features = ["smoker"]
    numeric_features = ["age", "bmi", "stress_level", "prior_incidents", "exercise_days"]

    for feat in binary_features:
        p_risk_given_true  = conditional_probability(data, "outcome", True, feat, True)
        p_risk_given_false = conditional_probability(data, "outcome", True, feat, False)
        p_feat             = marginal_probability(data, feat, True)
        # Bayesian lift
        likelihood  = p_risk_given_true
        evidence    = p_risky
        posterior   = bayes_posterior(p_feat, likelihood, evidence)
        report[feat] = {
            "P(risk | present)":  round(p_risk_given_true, 4),
            "P(risk | absent)":   round(p_risk_given_false, 4),
            "Bayesian_lift":      round(p_risk_given_true / p_risk_given_false, 3)
                                  if p_risk_given_false > 0 else float("inf"),
        }

    for feat in numeric_features:
        binned = bin_feature(data, feat, bins=4)
        bin_key = f"{feat}_bin"
        probs = []
        for b in range(4):
            p = conditional_probability(binned, "outcome", True, bin_key, b)
            probs.append(round(p, 4))
        report[feat] = {
            "P(risk | quartile_0)": probs[0],
            "P(risk | quartile_1)": probs[1],
            "P(risk | quartile_2)": probs[2],
            "P(risk | quartile_3)": probs[3],
            "risk_entropy":         round(entropy([max(p, 1e-9) for p in probs]), 4),
        }

    return report, p_risky


# ── Monte-Carlo Risk Simulation ────────────────────────────────────────────────

def monte_carlo_risk(data: list[dict], trials: int = 10_000, seed: int = 7) -> dict:
    """
    Bootstrap simulation: resample dataset with replacement and compute
    distribution of overall risk probability.
    """
    random.seed(seed)
    n = len(data)
    estimates = []
    for _ in range(trials):
        sample = [data[random.randint(0, n - 1)] for _ in range(n)]
        p = sum(1 for row in sample if row["outcome"]) / n
        estimates.append(p)

    estimates.sort()
    mean_p  = sum(estimates) / trials
    variance = sum((x - mean_p) ** 2 for x in estimates) / trials
    std_dev  = math.sqrt(variance)
    ci_lo   = estimates[int(0.025 * trials)]
    ci_hi   = estimates[int(0.975 * trials)]

    return {
        "mean_risk_probability":  round(mean_p, 4),
        "std_deviation":          round(std_dev, 4),
        "95%_CI_lower":           round(ci_lo, 4),
        "95%_CI_upper":           round(ci_hi, 4),
        "trials":                 trials,
    }


# ── Naive Bayes Classifier ─────────────────────────────────────────────────────

class NaiveBayesRiskClassifier:
    """
    Gaussian Naïve Bayes for continuous features + Bernoulli for binary.
    Applies Bayes' theorem: P(risk|X) ∝ P(X|risk)·P(risk)
    """

    def __init__(self):
        self.priors = {}
        self.stats  = {}   # {class: {feature: (mean, std) or {val: prob}}}
        self.binary = {"smoker"}
        self.cont   = {"age", "bmi", "exercise_days", "stress_level", "prior_incidents"}

    def fit(self, data: list[dict]):
        classes = [True, False]
        n = len(data)
        for cls in classes:
            subset = [row for row in data if row["outcome"] == cls]
            self.priors[cls] = len(subset) / n
            self.stats[cls]  = {}

            for feat in self.cont:
                vals = [row[feat] for row in subset]
                mean = sum(vals) / len(vals)
                var  = sum((v - mean) ** 2 for v in vals) / len(vals)
                self.stats[cls][feat] = (mean, math.sqrt(var) + 1e-6)

            for feat in self.binary:
                p = sum(1 for row in subset if row[feat]) / len(subset)
                self.stats[cls][feat] = p   # P(feat=True | class)

    def _gaussian_pdf(self, x: float, mean: float, std: float) -> float:
        exponent = -((x - mean) ** 2) / (2 * std ** 2)
        return (1 / (math.sqrt(2 * math.pi) * std)) * math.exp(exponent)

    def predict_proba(self, row: dict) -> dict[bool, float]:
        log_probs = {}
        for cls in [True, False]:
            log_p = math.log(self.priors[cls])
            for feat in self.cont:
                mean, std = self.stats[cls][feat]
                pdf = self._gaussian_pdf(row[feat], mean, std)
                log_p += math.log(max(pdf, 1e-300))
            for feat in self.binary:
                p_true = self.stats[cls][feat]
                p_feat = p_true if row[feat] else (1 - p_true)
                log_p += math.log(max(p_feat, 1e-300))
            log_probs[cls] = log_p

        # Normalise
        max_lp = max(log_probs.values())
        exp_probs = {k: math.exp(v - max_lp) for k, v in log_probs.items()}
        total = sum(exp_probs.values())
        return {k: v / total for k, v in exp_probs.items()}

    def evaluate(self, test_data: list[dict]) -> dict:
        tp = tn = fp = fn = 0
        for row in test_data:
            proba = self.predict_proba(row)
            pred  = proba[True] >= 0.5
            true  = row["outcome"]
            if pred and true:     tp += 1
            elif not pred and not true: tn += 1
            elif pred and not true:     fp += 1
            else:                       fn += 1
        acc  = (tp + tn) / len(test_data)
        prec = tp / (tp + fp) if (tp + fp) else 0
        rec  = tp / (tp + fn) if (tp + fn) else 0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
        return {"accuracy": round(acc,4), "precision": round(prec,4),
                "recall": round(rec,4), "f1_score": round(f1,4),
                "TP": tp, "TN": tn, "FP": fp, "FN": fn}


# ── High-Risk Profile Analysis ─────────────────────────────────────────────────

def high_risk_profiles(data: list[dict], top_n: int = 5) -> list[dict]:
    """Return top-N highest risk-score individuals with Naïve Bayes probability."""
    nb = NaiveBayesRiskClassifier()
    nb.fit(data)
    scored = []
    for i, row in enumerate(data):
        proba = nb.predict_proba(row)
        scored.append({
            "id":            i + 1,
            "age":           row["age"],
            "bmi":           row["bmi"],
            "smoker":        row["smoker"],
            "stress_level":  row["stress_level"],
            "prior_incidents": row["prior_incidents"],
            "risk_index":    round(risk_index(row), 4),
            "P(risk)":       round(proba[True], 4),
            "actual_outcome": row["outcome"],
        })
    scored.sort(key=lambda x: x["P(risk)"], reverse=True)
    return scored[:top_n]


# ── ASCII Bar Chart ────────────────────────────────────────────────────────────

def ascii_bar(label: str, value: float, width: int = 40) -> str:
    filled = int(value * width)
    bar = "█" * filled + "░" * (width - filled)
    return f"  {label:<28} [{bar}] {value:.2%}"


# ── Main Report ────────────────────────────────────────────────────────────────

def main():
    HEADER = "=" * 72

    print(HEADER)
    print("  RISK PROBABILITY ANALYSIS SYSTEM")
    print("  Author  : Zahir Zahoor Mir")
    print("  Project : Risk Probability Analysis")
    print(HEADER)

    # 1. Dataset
    print("\n[1] GENERATING SYNTHETIC DATASET  (n=500 records) ...")
    data = generate_dataset(n=500)
    n_risky = sum(1 for row in data if row["outcome"])
    print(f"    Total records  : {len(data)}")
    print(f"    Risky outcomes : {n_risky}  ({n_risky/len(data):.1%})")
    print(f"    Safe  outcomes : {len(data)-n_risky}  ({(len(data)-n_risky)/len(data):.1%})")

    # 2. Marginal & Joint Probabilities
    print(f"\n{HEADER}")
    print("[2] MARGINAL & JOINT PROBABILITY")
    print(HEADER)
    p_risk  = marginal_probability(data, "outcome", True)
    p_smoke = marginal_probability(data, "smoker",  True)
    p_joint = joint_probability(data, {"smoker": True, "outcome": True})
    p_s_r   = conditional_probability(data, "outcome", True, "smoker", True)
    p_ns_r  = conditional_probability(data, "outcome", True, "smoker", False)

    print(f"  P(risky outcome)               = {p_risk:.4f}  ({p_risk:.1%})")
    print(f"  P(smoker)                      = {p_smoke:.4f}  ({p_smoke:.1%})")
    print(f"  P(smoker ∩ risky)              = {p_joint:.4f}  ({p_joint:.1%})")
    print(f"  P(risk | smoker)               = {p_s_r:.4f}  ({p_s_r:.1%})")
    print(f"  P(risk | non-smoker)           = {p_ns_r:.4f}  ({p_ns_r:.1%})")

    # Bayes
    prior      = p_smoke
    likelihood = p_s_r
    evidence   = p_risk
    posterior  = bayes_posterior(prior, likelihood, evidence)
    print(f"\n  ── Bayes' Theorem ──────────────────────────────────────")
    print(f"  P(smoker | risky)  [Posterior]  = {posterior:.4f}  ({posterior:.1%})")
    print(f"  Formula: P(H|E) = P(E|H)·P(H) / P(E)")
    print(f"         = ({likelihood:.4f} × {prior:.4f}) / {evidence:.4f} = {posterior:.4f}")

    # 3. Risk Factor Report
    print(f"\n{HEADER}")
    print("[3] RISK FACTOR ANALYSIS  (Conditional Probabilities per Feature)")
    print(HEADER)
    report, _ = risk_factor_report(data)

    print("\n  ◆ SMOKER (binary feature)")
    sm = report["smoker"]
    print(ascii_bar("P(risk | smoker=True)",  sm["P(risk | present)"]))
    print(ascii_bar("P(risk | smoker=False)", sm["P(risk | absent)"]))
    print(f"    Bayesian lift (relative risk): {sm['Bayesian_lift']:.2f}×")

    numeric_labels = {
        "age":             ("Age",            ["18-36","36-54","54-72","72-80"]),
        "bmi":             ("BMI",            ["Low","Normal","High","Obese"]),
        "stress_level":    ("Stress Level",   ["Low","Moderate","High","Severe"]),
        "prior_incidents": ("Prior Incidents",["0","1","2","3-4"]),
        "exercise_days":   ("Exercise Days",  ["0-1","2-3","4-5","6-7"]),
    }

    for feat, (label, quartile_names) in numeric_labels.items():
        print(f"\n  ◆ {label.upper()} (quartile breakdown)")
        d = report[feat]
        for q in range(4):
            key = f"P(risk | quartile_{q})"
            bar_label = f"  Q{q+1}: {quartile_names[q]}"
            print(ascii_bar(bar_label, d[key]))
        print(f"    Risk entropy H: {d['risk_entropy']:.4f} bits  "
              f"(higher = more spread/uncertain)")

    # 4. Monte Carlo
    print(f"\n{HEADER}")
    print("[4] MONTE CARLO RISK SIMULATION  (10,000 bootstrap trials)")
    print(HEADER)
    mc = monte_carlo_risk(data, trials=10_000)
    print(f"  Mean risk probability  : {mc['mean_risk_probability']:.4f}  ({mc['mean_risk_probability']:.1%})")
    print(f"  Std deviation          : {mc['std_deviation']:.4f}")
    print(f"  95% Confidence Interval: [{mc['95%_CI_lower']:.4f}, {mc['95%_CI_upper']:.4f}]")
    print(f"  Trials                 : {mc['trials']:,}")

    # Visualise CI
    lo, hi, mean = mc['95%_CI_lower'], mc['95%_CI_upper'], mc['mean_risk_probability']
    scale = 50
    lo_pos   = int(lo * scale)
    hi_pos   = int(hi * scale)
    mean_pos = int(mean * scale)
    line = [" "] * (scale + 1)
    for i in range(lo_pos, hi_pos + 1):
        line[i] = "─"
    if 0 <= mean_pos <= scale:
        line[mean_pos] = "▲"
    print(f"\n  0%{'':>19}50%{'':>24}100%")
    print(f"  |{''.join(line)}|")
    print(f"  {'':>4}CI-lo={lo:.2%}   mean={mean:.2%}   CI-hi={hi:.2%}")

    # 5. Naive Bayes Classifier
    print(f"\n{HEADER}")
    print("[5] NAÏVE BAYES RISK CLASSIFIER  (Train/Test: 80/20 split)")
    print(HEADER)
    random.seed(99)
    shuffled = data[:]
    random.shuffle(shuffled)
    split = int(0.8 * len(shuffled))
    train, test = shuffled[:split], shuffled[split:]

    nb = NaiveBayesRiskClassifier()
    nb.fit(train)
    metrics = nb.evaluate(test)

    print(f"  Accuracy   : {metrics['accuracy']:.4f}  ({metrics['accuracy']:.1%})")
    print(f"  Precision  : {metrics['precision']:.4f}")
    print(f"  Recall     : {metrics['recall']:.4f}")
    print(f"  F1 Score   : {metrics['f1_score']:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"                  Predicted Risk  Predicted Safe")
    print(f"  Actual Risk   :       {metrics['TP']:>4}              {metrics['FN']:>4}   (TP / FN)")
    print(f"  Actual Safe   :       {metrics['FP']:>4}              {metrics['TN']:>4}   (FP / TN)")

    # 6. High-Risk Profiles
    print(f"\n{HEADER}")
    print("[6] TOP 5 HIGHEST RISK PROFILES")
    print(HEADER)
    profiles = high_risk_profiles(data, top_n=5)
    print(f"  {'ID':>4} {'Age':>4} {'BMI':>5} {'Smkr':>5} {'Stress':>6} "
          f"{'PriorInc':>9} {'RiskIdx':>8} {'P(risk)':>8} {'Actual':>7}")
    print("  " + "-" * 64)
    for p in profiles:
        print(f"  {p['id']:>4} {p['age']:>4} {p['bmi']:>5.1f} "
              f"{'Yes' if p['smoker'] else 'No':>5} {p['stress_level']:>6} "
              f"{p['prior_incidents']:>9} {p['risk_index']:>8.4f} "
              f"{p['P(risk)']:>8.4f} {'RISK' if p['actual_outcome'] else 'Safe':>7}")

    # 7. Probability Theory Summary
    print(f"\n{HEADER}")
    print("[7] PROBABILITY THEORY CONCEPTS APPLIED")
    print(HEADER)
    concepts = [
        ("Marginal Probability",    "P(A) — frequency of a single event in the dataset"),
        ("Conditional Probability", "P(A|B) — probability of A given B has occurred"),
        ("Bayes' Theorem",          "P(H|E) = P(E|H)·P(H)/P(E) — updating beliefs with evidence"),
        ("Joint Probability",       "P(A∩B) — probability of multiple events co-occurring"),
        ("Shannon Entropy",         "H = -Σ p·log₂(p) — uncertainty across risk quartiles"),
        ("Monte Carlo Simulation",  "Bootstrap resampling to estimate CI of risk probability"),
        ("Naïve Bayes Classifier",  "Probabilistic classifier applying Bayes' theorem per feature"),
        ("Law of Total Probability","P(B) = Σ P(B|Aᵢ)·P(Aᵢ) — implicit in marginal computation"),
    ]
    for concept, desc in concepts:
        print(f"  ▸ {concept:<30} {desc}")

    print(f"\n{HEADER}")
    print("  ANALYSIS COMPLETE — Zahir Zahoor Mir | Risk Probability Analysis")
    print(HEADER)


if __name__ == "__main__":
    main()
