"""
PCA and Probabilistic PCA (PPCA) implementations for factor modeling.

Both methods decompose returns X ∈ R^{T × N} into:
- Factor returns F ∈ R^{T × K}
- Factor loadings B ∈ R^{N × K}

PCA: X ≈ F @ B.T
PPCA: X = F @ B.T + ε, where ε ~ N(0, σ²I)
"""

import numpy as np
from scipy import linalg


def fit_pca(X, n_factors):
    """
    Standard PCA via eigendecomposition of covariance matrix.
    
    Decomposition:
    - Compute sample covariance: Σ = (1/T) X.T @ X
    - Eigendecomposition: Σ = V @ Λ @ V.T
    - Loadings: B = V[:, :K] @ sqrt(Λ[:K, :K])
    - Factor returns: F = X @ V[:, :K]
    
    Parameters
    ----------
    X : np.ndarray, shape (T, N)
        Returns matrix (time × assets), assumed mean-centered
    n_factors : int
        Number of factors to extract
        
    Returns
    -------
    dict with keys:
        'factors' : np.ndarray, shape (T, K) - factor returns
        'loadings' : np.ndarray, shape (N, K) - factor loadings
        'explained_var' : np.ndarray, shape (K,) - variance explained per factor
        'total_var' : float - total variance
    """
    T, N = X.shape
    
    if n_factors > min(T, N):
        raise ValueError(f"n_factors={n_factors} exceeds min(T, N)={min(T, N)}")
    
    # Center data
    X_centered = X - X.mean(axis=0, keepdims=True)
    
    # Covariance matrix: Σ = (1/T) X.T @ X
    cov = (X_centered.T @ X_centered) / T
    
    # Eigendecomposition (eigvals in ascending order by default)
    eigvals, eigvecs = linalg.eigh(cov)
    
    # Sort in descending order
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    
    # Select top K components
    eigvals_k = eigvals[:n_factors]
    eigvecs_k = eigvecs[:, :n_factors]
    
    # Guard against tiny/zero eigenvalues before taking square roots
    eigvals_k_safe = np.clip(eigvals_k, 1e-12, None)

    # Loadings: B = V @ sqrt(Λ)  (carry the factor variances)
    loadings = eigvecs_k @ np.diag(np.sqrt(eigvals_k_safe))

    # Factor returns: F = X @ V @ Λ^{-1/2}  (unit-variance factors, so that
    # the reconstruction F @ B.T = X @ V @ V.T is the proper PCA projection
    # and Cov(F) ≈ I keeps the risk decomposition consistent)
    factors = X_centered @ eigvecs_k @ np.diag(1.0 / np.sqrt(eigvals_k_safe))
    
    # Explained variance
    total_var = eigvals.sum()
    explained_var = eigvals_k
    
    return {
        'factors': factors,
        'loadings': loadings,
        'explained_var': explained_var,
        'total_var': total_var
    }


def fit_ppca(X, n_factors, tol=1e-6, max_iter=500):
    """
    Probabilistic PCA via Expectation-Maximization algorithm.
    
    Model:
    - x_t = B @ z_t + μ + ε_t
    - z_t ~ N(0, I_K)
    - ε_t ~ N(0, σ²I_N)
    
    EM Algorithm:
    E-step: Compute E[z_t | x_t] and E[z_t z_t.T | x_t]
    M-step: Update B and σ² using sufficient statistics
    
    Closed form (Tipping & Bishop, 1999):
    - M = B.T @ B + σ²I
    - E[z_t | x_t] = M^{-1} @ B.T @ (x_t - μ)
    - B_new from regression of X on E[Z]
    - σ²_new from residual variance
    
    Parameters
    ----------
    X : np.ndarray, shape (T, N)
        Returns matrix (time × assets)
    n_factors : int
        Number of latent factors
    tol : float
        Convergence tolerance on log-likelihood
    max_iter : int
        Maximum EM iterations
        
    Returns
    -------
    dict with keys:
        'factors' : np.ndarray, shape (T, K) - E[Z | X]
        'loadings' : np.ndarray, shape (N, K) - B
        'noise_var' : float - σ²
        'log_likelihood' : float - final log-likelihood
        'n_iter' : int - iterations until convergence
    """
    T, N = X.shape
    
    if n_factors > min(T, N):
        raise ValueError(f"n_factors={n_factors} exceeds min(T, N)={min(T, N)}")
    
    # Center data
    mu = X.mean(axis=0)
    X_centered = X - mu
    
    # Initialize B with PCA solution (more stable than random)
    pca_init = fit_pca(X, n_factors)
    B = pca_init['loadings'].copy()
    
    # Initialize noise variance
    sample_var = np.var(X_centered)
    sigma_sq = sample_var / 2
    
    log_like_old = -np.inf
    
    for iteration in range(max_iter):
        # E-step: Compute posterior moments
        # M = B.T @ B + σ²I
        M = B.T @ B + sigma_sq * np.eye(n_factors)
        M_inv = linalg.inv(M)
        
        # E[Z | X] = (B.T @ B + σ²I)^{-1} @ B.T @ X.T
        # Shape: (K, T)
        EZ = M_inv @ B.T @ X_centered.T
        
        # E[Z Z.T | X] = σ² M^{-1} + E[Z | X] @ E[Z | X].T
        # Summed over time
        EZZ = T * sigma_sq * M_inv + EZ @ EZ.T
        
        # M-step: Update parameters
        # B_new = X.T @ E[Z] @ (E[Z Z.T])^{-1}
        B_new = X_centered.T @ EZ.T @ linalg.inv(EZZ)
        
        # σ²_new = (1 / TN) Σ_t ||x_t - B E[z_t]||²
        residual = X_centered - EZ.T @ B_new.T
        sigma_sq_new = np.sum(residual ** 2) / (T * N)
        
        # Ensure numerical stability
        sigma_sq_new = max(sigma_sq_new, 1e-10)
        
        # Log-likelihood (for convergence check)
        # L = -TN/2 log(2π) - T/2 log|C| - 1/2 Σ_t (x_t - μ).T @ C^{-1} @ (x_t - μ)
        # C = B @ B.T + σ²I
        C = B_new @ B_new.T + sigma_sq_new * np.eye(N)
        
        try:
            sign, logdet = np.linalg.slogdet(C)
            if sign <= 0:
                logdet = np.inf
            log_like = -0.5 * T * (N * np.log(2 * np.pi) + logdet)
            
            # Trace term: tr(C^{-1} X.T @ X)
            C_inv = linalg.inv(C)
            trace_term = np.trace(C_inv @ X_centered.T @ X_centered)
            log_like -= 0.5 * trace_term
            
        except linalg.LinAlgError:
            # Singular matrix, break
            break
        
        # Check convergence
        if abs(log_like - log_like_old) < tol:
            B = B_new
            sigma_sq = sigma_sq_new
            break
        
        log_like_old = log_like
        B = B_new
        sigma_sq = sigma_sq_new
    
    # Final E-step for factor returns
    M = B.T @ B + sigma_sq * np.eye(n_factors)
    M_inv = linalg.inv(M)
    factors = X_centered @ B @ M_inv
    
    return {
        'factors': factors,
        'loadings': B,
        'noise_var': sigma_sq,
        'log_likelihood': log_like_old,
        'n_iter': iteration + 1
    }