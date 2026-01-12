"""
Evaluation metrics for factor models.

Metrics:
- Reconstruction error
- Explained variance
- Factor stability
- Latent conditioning
"""

import numpy as np
from scipy import linalg


def reconstruction_error(X, X_hat):
    """
    Mean squared reconstruction error.
    
    MSE = (1 / TN) Σ ||X - X_hat||²_F
    
    Parameters
    ----------
    X : np.ndarray, shape (T, N)
        Original returns
    X_hat : np.ndarray, shape (T, N)
        Reconstructed returns
        
    Returns
    -------
    float
        Mean squared error
    """
    if X.shape != X_hat.shape:
        raise ValueError("X and X_hat must have same shape")
    
    return np.mean((X - X_hat) ** 2)


def explained_variance(X, X_hat):
    """
    Explained variance ratio.
    
    R² = 1 - (Var(X - X_hat) / Var(X))
    
    Parameters
    ----------
    X : np.ndarray, shape (T, N)
        Original returns
    X_hat : np.ndarray, shape (T, N)
        Reconstructed returns
        
    Returns
    -------
    float
        Explained variance ratio (0 to 1)
    """
    if X.shape != X_hat.shape:
        raise ValueError("X and X_hat must have same shape")
    
    residual_var = np.var(X - X_hat)
    total_var = np.var(X)
    
    if total_var == 0:
        return 1.0 if residual_var == 0 else 0.0
    
    r_squared = 1.0 - (residual_var / total_var)
    return max(r_squared, 0.0)


def factor_stability(Z, window=20):
    """
    Factor stability via rolling cosine similarity.
    
    Measures how stable factor directions are over time by computing
    cosine similarity between factor covariances in adjacent windows.
    
    Process:
    1. Split time series into overlapping windows
    2. Compute factor covariance in each window
    3. Compute cosine similarity between consecutive covariances
    4. Return mean similarity
    
    Parameters
    ----------
    Z : np.ndarray, shape (T, K)
        Time series of latent factors
    window : int
        Rolling window size
        
    Returns
    -------
    float
        Mean cosine similarity (0 to 1, higher is more stable)
    """
    T, K = Z.shape
    
    if T < 2 * window:
        raise ValueError(f"Time series too short for window={window}")
    
    # Number of windows
    n_windows = T - window + 1
    
    similarities = []
    
    for i in range(n_windows - 1):
        # Current and next window
        Z_curr = Z[i:i+window]
        Z_next = Z[i+1:i+1+window]
        
        # Compute covariances
        cov_curr = np.cov(Z_curr.T)
        cov_next = np.cov(Z_next.T)
        
        # Flatten to vectors
        cov_curr_vec = cov_curr.flatten()
        cov_next_vec = cov_next.flatten()
        
        # Cosine similarity
        norm_curr = linalg.norm(cov_curr_vec)
        norm_next = linalg.norm(cov_next_vec)
        
        if norm_curr > 0 and norm_next > 0:
            cos_sim = np.dot(cov_curr_vec, cov_next_vec) / (norm_curr * norm_next)
            cos_sim = np.clip(cos_sim, -1.0, 1.0)
            similarities.append(cos_sim)
    
    if not similarities:
        return 0.0
    
    return np.mean(similarities)


def latent_condition_number(Z):
    """
    Condition number of latent factor covariance matrix.
    
    Measures how well-conditioned the factor covariance is:
    κ(Σ) = λ_max / λ_min
    
    Lower values indicate better-conditioned (more stable) factors.
    
    Parameters
    ----------
    Z : np.ndarray, shape (T, K)
        Time series of latent factors
        
    Returns
    -------
    float
        Condition number (≥ 1)
    """
    T, K = Z.shape
    
    if T < K:
        raise ValueError("Need T >= K for stable covariance estimation")
    
    # Compute covariance
    cov = np.cov(Z.T)
    
    # Eigenvalues
    eigvals = linalg.eigvalsh(cov)
    eigvals = eigvals[eigvals > 1e-12]  # Filter near-zero
    
    if len(eigvals) == 0:
        return np.inf
    
    return eigvals.max() / eigvals.min()