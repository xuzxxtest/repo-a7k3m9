import numpy as np
from sklearn.metrics import (
    f1_score, roc_auc_score, average_precision_score,
    precision_recall_curve, confusion_matrix
)
from scipy.stats import entropy, bootstrap
import warnings
warnings.filterwarnings('ignore')


def compute_metrics(y_true, y_pred, y_prob):
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    return {
        'f1': f1,
        'auc': auc,
        'pr_auc': pr_auc
    }


def compute_per_chain_metrics(y_true, y_pred, y_prob, chain_ids):
    results = {}
    unique_chains = np.unique(chain_ids)
    for chain in unique_chains:
        mask = chain_ids == chain
        if mask.sum() == 0:
            continue
        y_t = y_true[mask]
        y_p = y_pred[mask]
        y_pr = y_prob[mask]
        
        if len(np.unique(y_t)) < 2:
            results[chain] = {
                'f1': 0.0,
                'auc': 0.0,
                'pr_auc': 0.0,
                'n_samples': int(mask.sum())
            }
            continue
            
        results[chain] = {
            **compute_metrics(y_t, y_p, y_pr),
            'n_samples': int(mask.sum())
        }
    return results


def compute_kl_divergence(features_dict):
    chain_names = sorted(features_dict.keys())
    K = len(chain_names)
    kl_matrix = np.zeros((K, K))
    
    means = {}
    covs = {}
    for name in chain_names:
        data = features_dict[name]
        means[name] = np.mean(data, axis=0)
        cov = np.cov(data, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[cov]])
        cov += np.eye(cov.shape[0]) * 1e-6
        covs[name] = cov
    
    def gaussian_kl(mu1, sigma1, mu2, sigma2):
        d = mu1.shape[0]
        sigma2_inv = np.linalg.inv(sigma2)
        diff = mu2 - mu1
        
        trace_term = np.trace(sigma2_inv @ sigma1)
        quad_term = diff.T @ sigma2_inv @ diff
        logdet_term = np.log(np.linalg.det(sigma2) / np.linalg.det(sigma1))
        
        kl = 0.5 * (trace_term + quad_term - d + logdet_term)
        return max(0, kl)
    
    for i, c1 in enumerate(chain_names):
        for j, c2 in enumerate(chain_names):
            if i == j:
                kl_matrix[i, j] = 0.0
            else:
                kl = gaussian_kl(means[c1], covs[c1], means[c2], covs[c2])
                kl_matrix[i, j] = kl
    
    return kl_matrix, chain_names


def bootstrap_ci(y_true, y_pred, y_prob, n_resamples=10000, random_state=42):
    rng = np.random.RandomState(random_state)
    n = len(y_true)
    f1_scores = []
    
    for _ in range(n_resamples):
        idx = rng.choice(n, size=n, replace=True)
        f1_scores.append(f1_score(y_true[idx], y_pred[idx], zero_division=0))
    
    f1_scores = np.array(f1_scores)
    ci_lower = np.percentile(f1_scores, 2.5)
    ci_upper = np.percentile(f1_scores, 97.5)
    return ci_lower, ci_upper


def cohens_d(x, y):
    nx = len(x)
    ny = len(y)
    dof = nx + ny - 2
    pooled_std = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / dof)
    if pooled_std == 0:
        return 0.0
    return (np.mean(x) - np.mean(y)) / pooled_std


def paired_ttest(scores_a, scores_b):
    from scipy.stats import ttest_rel
    t_stat, p_value = ttest_rel(scores_a, scores_b)
    return t_stat, p_value