import numpy as np
import scipy.stats as stats
import itertools
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings

def calculate_psr(returns: np.ndarray, benchmark_sr: float = 0.0, periods_per_year: int = 252*390/5) -> tuple[float, float, float, float]:
    """
    Calculates the Probabilistic Sharpe Ratio (PSR).
    Returns (PSR, Sharpe Ratio, Skewness, Kurtosis)
    """
    if len(returns) < 2:
        return 0.0, 0.0, 0.0, 0.0
        
    mean_ret = np.mean(returns)
    std_ret = np.std(returns)
    
    if std_ret == 0:
        return 0.0, 0.0, 0.0, 0.0
        
    # Observed Sharpe (Annualized)
    obs_sr = (mean_ret / std_ret) * np.sqrt(periods_per_year)
    
    # Calculate Moments on raw returns
    skewness = stats.skew(returns)
    kurtosis = stats.kurtosis(returns, fisher=False) # Pearson's kurtosis (normal = 3.0)
    
    # Number of observations
    n = len(returns)
    
    # Variance of the Sharpe Ratio estimate
    sr_var = (1 - skewness * obs_sr + ((kurtosis - 1) / 4) * obs_sr**2) / (n - 1)
    
    if sr_var <= 0:
        return 0.0, obs_sr, skewness, kurtosis
        
    # Calculate Probabilistic Sharpe Ratio
    z_value = (obs_sr - benchmark_sr) / np.sqrt(sr_var)
    psr = stats.norm.cdf(z_value)
    
    return psr, obs_sr, skewness, kurtosis

def get_effective_trials(historical_returns_matrix: np.ndarray) -> int:
    """
    Estimates the effective number of independent trials (N_eff) using unsupervised clustering 
    on the correlation matrix of past return vectors.
    """
    if len(historical_returns_matrix) <= 1:
        return 1
        
    # Standardize length (pad or truncate to min length for correlation)
    min_len = min(len(r) for r in historical_returns_matrix)
    truncated_matrix = np.array([r[:min_len] for r in historical_returns_matrix])
    
    # Calculate correlation matrix
    # Add small noise to prevent zero variance issues
    noise = np.random.normal(0, 1e-8, truncated_matrix.shape)
    corr_matrix = np.corrcoef(truncated_matrix + noise)
    
    # Convert correlation to distance
    dist_matrix = np.sqrt(0.5 * (1 - corr_matrix))
    
    # Fill any NaNs that might occur from flat lines
    dist_matrix = np.nan_to_num(dist_matrix, 0)
    
    max_clusters = min(10, len(historical_returns_matrix) - 1)
    if max_clusters < 2:
        return len(historical_returns_matrix)
        
    best_n_clusters = 1
    best_score = -1.0
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n_clusters in range(2, max_clusters + 1):
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(dist_matrix)
            
            # Require at least two distinct clusters to compute silhouette
            if len(set(cluster_labels)) > 1:
                score = silhouette_score(dist_matrix, cluster_labels, metric='precomputed')
                if score > best_score:
                    best_score = score
                    best_n_clusters = n_clusters
                    
    return best_n_clusters

def calculate_dsr(master_returns: np.ndarray, historical_returns_matrix: list, periods_per_year: int = 252*390/5) -> float:
    """
    Calculates the Deflated Sharpe Ratio (DSR) by computing the expected maximum Sharpe ratio 
    given the number of effective independent trials, and using it as the benchmark.
    """
    n_eff = get_effective_trials(historical_returns_matrix)
    
    # Euler-Mascheroni constant
    euler_gamma = 0.5772156649
    
    # Expected maximum Sharpe ratio from N independent trials
    if n_eff > 1:
        expected_max_sr = np.sqrt(2 * np.log(n_eff)) + (np.log(np.log(n_eff)) + np.log(4 * np.pi)) / (2 * np.sqrt(2 * np.log(n_eff)))
    else:
        expected_max_sr = 0.0
        
    psr, _, _, _ = calculate_psr(master_returns, benchmark_sr=expected_max_sr, periods_per_year=periods_per_year)
    return psr, expected_max_sr, n_eff

def calculate_pbo_cscv(returns: np.ndarray, n_splits: int = 10) -> float:
    """
    Calculates the Probability of Backtest Overfitting (PBO) using Combinatorially Symmetric Cross-Validation (CSCV).
    This is a simplified programmatic version evaluating the rank degradation of sub-blocks.
    """
    if len(returns) < n_splits * 2:
        return 1.0 # Not enough data
        
    block_size = len(returns) // n_splits
    blocks = [returns[i * block_size:(i + 1) * block_size] for i in range(n_splits)]
    
    # Generate all combinations for half the blocks (e.g., 5 choosing from 10)
    S = n_splits // 2
    combinations = list(itertools.combinations(range(n_splits), S))
    
    # To save compute, cap combinations to random sample if > 252 (10 splits = 252 combos)
    if len(combinations) > 252:
        np.random.seed(42)
        idx = np.random.choice(len(combinations), 252, replace=False)
        combinations = [combinations[i] for i in idx]
        
    is_performance = []
    oos_performance = []
    
    for train_indices in combinations:
        train_blocks = [blocks[i] for i in train_indices]
        test_indices = [i for i in range(n_splits) if i not in train_indices]
        test_blocks = [blocks[i] for i in test_indices]
        
        train_returns = np.concatenate(train_blocks)
        test_returns = np.concatenate(test_blocks)
        
        # Simple Sharpe for ranking inside CSCV
        tr_mean, tr_std = np.mean(train_returns), np.std(train_returns)
        is_sr = tr_mean / tr_std if tr_std > 0 else 0
        
        te_mean, te_std = np.mean(test_returns), np.std(test_returns)
        oos_sr = te_mean / te_std if te_std > 0 else 0
        
        is_performance.append(is_sr)
        oos_performance.append(oos_sr)
        
    # Calculate PBO: probability that an IS optimized strategy ranks below median OOS
    # Since we are evaluating ONE strategy architecture's performance degradation over time
    # rather than choosing among thousands of strategies, we adapt PBO slightly:
    # How often does this strategy's "good" IS periods lead to "bad" OOS periods?
    
    median_oos = np.median(oos_performance)
    
    # Sort combinations by IS performance (best to worst)
    sorted_indices = np.argsort(is_performance)[::-1]
    
    # Take top 20% of IS performances
    top_is_indices = sorted_indices[:max(1, len(combinations) // 5)]
    
    # Count how many of these top IS combinations perform below the OOS median
    degradation_count = sum(1 for i in top_is_indices if oos_performance[i] < median_oos)
    
    pbo = degradation_count / len(top_is_indices)
    
    return pbo
