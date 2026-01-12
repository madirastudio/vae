"""
Portfolio risk decomposition using linear factor model.

Factor model:
- r = B @ f + ε
- Cov(r) = B @ Σ_f @ B.T + D

Portfolio variance:
- σ²_p = w.T @ Cov(r) @ w
       = w.T @ B @ Σ_f @ B.T @ w + w.T @ D @ w
       = (factor risk) + (idiosyncratic risk)

Per-factor contribution:
- Risk_k = w.T @ B[:, k] @ Σ_f[k, :] @ B.T @ w
"""

import numpy as np


def factor_risk_decomposition(w, B, Sigma_f, D):
    """
    Decompose portfolio variance into factor and idiosyncratic components.
    
    Model:
    - r_i = Σ_k B_ik f_k + ε_i
    - Var(f) = Σ_f
    - Var(ε_i) = D_i
    
    Portfolio variance:
    - σ²_p = w.T @ (B @ Σ_f @ B.T + diag(D)) @ w
    
    Decomposition:
    - Total variance = Σ_k (factor k contribution) + idiosyncratic
    - Factor k contribution: w.T @ B[:, k:k+1] @ Σ_f[k:k+1, :] @ B.T @ w
    
    Parameters
    ----------
    w : np.ndarray, shape (N,)
        Portfolio weights (should sum to 1)
    B : np.ndarray, shape (N, K)
        Factor loadings
    Sigma_f : np.ndarray, shape (K, K)
        Factor covariance matrix
    D : np.ndarray, shape (N,)
        Idiosyncratic variances (diagonal elements)
        
    Returns
    -------
    dict with keys:
        'total_var' : float
            Total portfolio variance
        'factor_var' : float
            Total factor variance contribution
        'idiosync_var' : float
            Idiosyncratic variance contribution
        'factor_contributions' : np.ndarray, shape (K,)
            Per-factor variance contributions
        'factor_pct' : np.ndarray, shape (K,)
            Per-factor percentage contributions
        'idiosync_pct' : float
            Idiosyncratic percentage contribution
    """
    N, K = B.shape
    
    # Validate inputs
    if w.shape[0] != N:
        raise ValueError(f"w has {w.shape[0]} elements, expected {N}")
    if Sigma_f.shape != (K, K):
        raise ValueError(f"Sigma_f shape {Sigma_f.shape}, expected ({K}, {K})")
    if D.shape[0] != N:
        raise ValueError(f"D has {D.shape[0]} elements, expected {N}")
    
    # Portfolio exposures to factors: β_p = B.T @ w
    beta_p = B.T @ w  # Shape (K,)
    
    # Factor variance: β_p.T @ Σ_f @ β_p
    factor_var = beta_p @ Sigma_f @ beta_p
    
    # Idiosyncratic variance: w.T @ D @ w
    idiosync_var = w @ (D * w)
    
    # Total variance
    total_var = factor_var + idiosync_var
    
    # Per-factor contributions
    # Contribution of factor k = w.T @ B[:, k] @ Σ_f[k, :] @ B.T @ w
    # This can be computed as: (B.T @ w)[k] * (Σ_f[k, :] @ B.T @ w)
    factor_contributions = np.zeros(K)
    
    for k in range(K):
        # Exposure to factor k
        exposure_k = beta_p[k]
        
        # Risk contribution from factor k through all covariances
        risk_from_k = Sigma_f[k, :] @ beta_p
        
        factor_contributions[k] = exposure_k * risk_from_k
    
    # Percentage contributions
    if total_var > 0:
        factor_pct = 100.0 * factor_contributions / total_var
        idiosync_pct = 100.0 * idiosync_var / total_var
    else:
        factor_pct = np.zeros(K)
        idiosync_pct = 0.0
    
    return {
        'total_var': total_var,
        'factor_var': factor_var,
        'idiosync_var': idiosync_var,
        'factor_contributions': factor_contributions,
        'factor_pct': factor_pct,
        'idiosync_pct': idiosync_pct
    }