"""
Out-of-sample evaluation of PCA / PPCA / Conditional beta-VAE.

Splits the return panel chronologically (first 80% train, last 20% test),
fits/loads each model on the TRAIN window only, and reports reconstruction
R^2 on both the train window and the held-out TEST window. Out-of-sample R^2
is the number that actually reflects a factor model's usefulness.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.pca import fit_pca, fit_ppca
from src.vae import ConditionalBetaVAE

ROOT = Path(__file__).resolve().parent.parent
N_FACTORS = 10
LATENT_DIM = 10
SPLIT = 0.8


def r2(X, X_hat):
    return 1.0 - np.var(X - X_hat) / np.var(X)


def main():
    returns = pd.read_parquet(ROOT / "data/processed/returns.parquet")
    X = returns.fillna(0).values
    c = returns.mean(axis=1).values.reshape(-1, 1)  # market conditioning

    split = int(SPLIT * len(X))
    X_tr, X_te = X[:split], X[split:]
    c_tr, c_te = c[:split], c[split:]

    # Center using TRAIN mean only (no test leakage)
    mu = X_tr.mean(axis=0, keepdims=True)
    Xc_tr, Xc_te = X_tr - mu, X_te - mu

    rows = []

    # ---- PCA: fit subspace on train, project test onto it ----
    pca = fit_pca(X_tr, N_FACTORS)
    # Recover orthonormal basis V from unit-variance factors: B = V sqrt(Lambda)
    lam = pca["explained_var"]
    V = pca["loadings"] / np.sqrt(lam)              # (N, K) orthonormal columns
    rec_tr = Xc_tr @ V @ V.T
    rec_te = Xc_te @ V @ V.T
    rows.append(("PCA", r2(Xc_tr, rec_tr), r2(Xc_te, rec_te)))

    # ---- PPCA: fit on train, posterior-mean reconstruct test ----
    ppca = fit_ppca(X_tr, N_FACTORS)
    B, s2 = ppca["loadings"], ppca["noise_var"]
    M_inv = np.linalg.inv(B.T @ B + s2 * np.eye(N_FACTORS))
    rec_tr = (Xc_tr @ B @ M_inv) @ B.T
    rec_te = (Xc_te @ B @ M_inv) @ B.T
    rows.append(("PPCA", r2(Xc_tr, rec_tr), r2(Xc_te, rec_te)))

    # ---- VAE: model was trained on the train split; reconstruct each split ----
    # Use the posterior MEAN (mu), not a stochastic z sample: sampling injects
    # N(0, sigma^2) noise into the reconstruction and needlessly depresses R^2.
    # Mean reconstruction is the standard deterministic VAE inference path.
    model = ConditionalBetaVAE(input_dim=X.shape[1], latent_dim=LATENT_DIM)
    model.load_state_dict(torch.load(ROOT / "results/vae_model.pt"))
    model.eval()
    with torch.no_grad():
        mu_tr, _ = model.encode(torch.FloatTensor(X_tr), torch.FloatTensor(c_tr))
        mu_te, _ = model.encode(torch.FloatTensor(X_te), torch.FloatTensor(c_te))
        rec_tr = model.decode(mu_tr, torch.FloatTensor(c_tr)).numpy()
        rec_te = model.decode(mu_te, torch.FloatTensor(c_te)).numpy()
    rows.append(("VAE", r2(X_tr, rec_tr), r2(X_te, rec_te)))

    df = pd.DataFrame(rows, columns=["Model", "R2_train", "R2_test"])
    df["Overfit_gap"] = df["R2_train"] - df["R2_test"]
    print(f"\nChronological split: train={split} days, test={len(X)-split} days\n")
    print(df.round(4).to_string(index=False))

    out = ROOT / "results/tables/oos_evaluation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nSaved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
