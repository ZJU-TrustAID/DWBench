import numpy as np
from scipy import stats
from scipy.stats import ttest_rel
from sklearn.metrics import roc_curve
import random

def get_sample_significance(watermarked_scores, benign_scores, fpr=0.05):
    y_true = np.concatenate([np.ones_like(watermarked_scores), np.zeros_like(benign_scores)])
    y_scores = np.concatenate([watermarked_scores, benign_scores])
    all_fprs, all_tprs, thresholds = roc_curve(y_true, y_scores)
    tpr_at_target_fpr = np.interp(fpr, all_fprs, all_tprs)

    return tpr_at_target_fpr


def run_statistical_audit(
    benign_probabilities,
    watermarked_probabilities,
    sample_size,
    num_trials,
    alpha,
    threshold
):
    assert len(benign_probabilities) == len(watermarked_probabilities), \
        "Input probability lists must have the same length."

    paired_data = list(zip(benign_probabilities, watermarked_probabilities))

    w_b_diff = [float(w - b) for b, w in paired_data]
    mean_diff = float(np.mean(w_b_diff))
    std_diff = float(np.std(w_b_diff, ddof=1))
    print(f"Mean difference (watermarked - benign): {mean_diff:.4f}, Std Dev: {std_diff:.4f}")

    if not paired_data:
        print("Warning: Input data is empty. Returning benign judgement.")
        return {
            "pass_rate": 0.0,
            "passed_trials": 0,
            "total_trials": num_trials,
            "judgement": "benign"
        }

    passed_trials = 0
    p_values = []

    for _ in range(num_trials):
        sample_pairs = random.choices(paired_data, k=sample_size)
        benign_sample = [p[0] for p in sample_pairs]
        watermarked_sample = [p[1] for p in sample_pairs]
        _, p_value = ttest_rel(benign_sample, watermarked_sample, alternative='less')
        if p_value < alpha:
            passed_trials += 1

        p_values.append(p_value)

    pass_rate = passed_trials / num_trials
    judgement = "watermarked" if pass_rate >= threshold else "benign"

    return {
        "pass_rate": pass_rate,
        "passed_trials": passed_trials,
        "total_trials": num_trials,
        "judgement": judgement,
        "wbdiff_mean": mean_diff,
        "wbdiff_std": std_diff,
        "p_values": p_values,
        "num_trials": num_trials,
        "sample_size": sample_size,
        "alpha": alpha,
        "threshold": threshold
    }

def batched_ttest(benign_probabilities, watermarked_probabilities, batch_size=120):
    assert len(benign_probabilities) == len(
        watermarked_probabilities
    ), "The lengths of benign and watermarked probabilities must match."

    total_samples = len(benign_probabilities)
    num_batches = (
        total_samples + batch_size - 1
    ) // batch_size

    t_stats = []
    p_values = []

    for i in range(num_batches):
        start = i * batch_size
        end = min((i + 1) * batch_size, total_samples)

        benign_batch = benign_probabilities[start:end]
        watermarked_batch = watermarked_probabilities[start:end]

        t_stat, p_value = ttest_rel(benign_batch, watermarked_batch, alternative="less")
        t_stats.append(t_stat)
        p_values.append(p_value)

    mean_t_stat = np.mean(t_stats)
    mean_p_value = np.mean(p_values)

    print(f"\n--- Final Results ---")
    print(f"Mean T-statistic: {mean_t_stat:.4f}")
    print(f"Mean P-value: {mean_p_value:.4e}")

    return {
        "mean_t_stat": mean_t_stat,
        "mean_p_value": mean_p_value,
        "batch_results": list(zip(t_stats, p_values)),
    }


def batched_effect_size(
    benign_probabilities, watermarked_probabilities, batch_size=120
):
    assert len(benign_probabilities) == len(
        watermarked_probabilities
    ), "The lengths of benign and watermarked probabilities must match."

    benign_probabilities = np.array(benign_probabilities)
    watermarked_probabilities = np.array(watermarked_probabilities)

    total_samples = len(benign_probabilities)
    num_batches = (
        total_samples + batch_size - 1
    ) // batch_size

    effect_sizes = []

    for i in range(num_batches):
        start = i * batch_size
        end = min((i + 1) * batch_size, total_samples)
        benign_batch = benign_probabilities[start:end]
        watermarked_batch = watermarked_probabilities[start:end]
        diff_batch = benign_batch - watermarked_batch
        mean_diff = np.mean(diff_batch)
        std_diff = np.std(diff_batch, ddof=1)

        if std_diff == 0:
            effect_size = 0.0
        else:
            effect_size = mean_diff / std_diff

        effect_sizes.append(effect_size)

    mean_effect_size = np.mean(effect_sizes)

    return {"mean_effect_size": mean_effect_size, "batch_results": effect_sizes}


def calculate_power(effect_size, sample_size, alpha=0.01, alternative="smaller"):
    df = sample_size - 1
    ncp = effect_size * np.sqrt(sample_size)
    if alternative == "smaller" or alternative == "less":
        critical_t = stats.t.ppf(alpha, df)
        power = stats.nct.cdf(critical_t, df, ncp)
    elif alternative == "greater" or alternative == "larger":
        critical_t = stats.t.ppf(1 - alpha, df)
        power = 1 - stats.nct.cdf(critical_t, df, ncp)
    else:
        critical_t_lower = stats.t.ppf(alpha/2, df)
        critical_t_upper = stats.t.ppf(1 - alpha/2, df)
        power = stats.nct.cdf(critical_t_lower, df, ncp) + (1 - stats.nct.cdf(critical_t_upper, df, ncp))

    return power


def batched_power(
    benign_probabilities, watermarked_probabilities, batch_size=120, alpha=0.01
):
    effect_size_results = batched_effect_size(
        benign_probabilities, watermarked_probabilities, batch_size
    )
    batch_effect_sizes = effect_size_results["batch_results"]
    powers = []

    for i, effect_size in enumerate(batch_effect_sizes):
        power = calculate_power(
            effect_size=effect_size,
            sample_size=min(batch_size, len(benign_probabilities) - i * batch_size),
            alpha=alpha,
            alternative="smaller",
        )
        powers.append(power)

    mean_power = np.mean(powers)

    return {"mean_power": mean_power, "batch_results": powers}


def calculate_raw_statistics(
    benign_probabilities, watermarked_probabilities, alpha=0.01
):
    benign_probabilities = np.array(benign_probabilities)
    watermarked_probabilities = np.array(watermarked_probabilities)
    t_stat, p_value = ttest_rel(
        benign_probabilities, watermarked_probabilities, alternative="less"
    )
    diff_array = benign_probabilities - watermarked_probabilities
    mean_diff = np.mean(diff_array)
    std_diff = np.std(diff_array, ddof=1)
    if std_diff == 0:
        effect_size = 0.0
    else:
        effect_size = mean_diff / std_diff

    sample_size = len(benign_probabilities)
    power = calculate_power(effect_size, sample_size, alpha, "smaller")

    return {
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "effect_size": float(effect_size),
        "power": float(power),
        "sample_size": sample_size,
    }
