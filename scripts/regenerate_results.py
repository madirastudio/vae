"""
Regenerate evaluation and risk-decomposition tables + figures for all models.

Mirrors notebooks 4 and 5 but with two corrections applied consistently:
  * The VAE is reconstructed from the posterior MEAN (deterministic), not a
    stochastic z sample.
  * Reconstructions/metrics use the retrained, regularised VAE weights.

Run after scripts/train_vae.py. Outputs:
  results/tables/evaluation_summary.csv
  results/tables/risk_decomposition_summary.csv
  results/figures/04_metrics_comparison.png
  results/figures/04_factor_correlations.png
  results/figures/05_risk_attribution.png
  results/figures/05_factor_contributions.png
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from src.vae import ConditionalBetaVAE
from src.metrics import (reconstruction_error, explained_variance,
                         factor_stability, latent_condition_number)
from src.risk import factor_risk_decomposition

sns.set_style("whitegrid")
COLORS = ["steelblue", "orange", "green"]
MODELS = ["PCA", "PPCA", "VAE"]


def load_everything():
    returns = pd.read_parquet(ROOT / "data/processed/returns.parquet")
    X = returns.fillna(0).values
    market = returns.mean(axis=1).values.reshape(-1, 1)

    factors = {
        "PCA": pd.read_parquet(ROOT / "results/pca_factors.parquet").values,
        "PPCA": pd.read_parquet(ROOT / "results/ppca_factors.parquet").values,
        "VAE": pd.read_parquet(ROOT / "results/vae_factors.parquet").values,
    }
    loadings = {
        "PCA": pd.read_parquet(ROOT / "results/pca_loadings.parquet").values,
        "PPCA": pd.read_parquet(ROOT / "results/ppca_loadings.parquet").values,
    }

    model = ConditionalBetaVAE(input_dim=X.shape[1], latent_dim=10)
    model.load_state_dict(torch.load(ROOT / "results/vae_model.pt"))
    model.eval()
    with torch.no_grad():
        mu, _ = model.encode(torch.FloatTensor(X), torch.FloatTensor(market))
        vae_recon = model.decode(mu, torch.FloatTensor(market)).numpy()

    recon = {
        "PCA": factors["PCA"] @ loadings["PCA"].T,
        "PPCA": factors["PPCA"] @ loadings["PPCA"].T,
        "VAE": vae_recon,
    }
    return returns, X, factors, loadings, recon


def evaluation_summary(X, factors, recon):
    rows = []
    for m in MODELS:
        rows.append({
            "Model": m,
            "MSE": reconstruction_error(X, recon[m]),
            "R2": explained_variance(X, recon[m]),
            "Stability": factor_stability(factors[m], window=60),
            "Condition": latent_condition_number(factors[m]),
        })
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/tables/evaluation_summary.csv", index=False)
    print("Evaluation summary:\n", df.round(4).to_string(index=False), "\n")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].bar(MODELS, df["MSE"], color=COLORS)
    axes[0, 0].set_title("Reconstruction Error (Lower is Better)"); axes[0, 0].set_ylabel("MSE")
    axes[0, 1].bar(MODELS, df["R2"], color=COLORS)
    axes[0, 1].set_title("Explained Variance (Higher is Better)"); axes[0, 1].set_ylabel("R²"); axes[0, 1].set_ylim([0, 1])
    axes[1, 0].bar(MODELS, df["Stability"], color=COLORS)
    axes[1, 0].set_title("Factor Stability (Higher is Better)"); axes[1, 0].set_ylabel("Stability"); axes[1, 0].set_ylim([0, 1])
    axes[1, 1].bar(MODELS, df["Condition"], color=COLORS)
    axes[1, 1].set_title("Conditioning (Lower is Better)"); axes[1, 1].set_ylabel("Condition Number (log)"); axes[1, 1].set_yscale("log")
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(ROOT / "results/figures/04_metrics_comparison.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, m in zip(axes, MODELS):
        sns.heatmap(np.corrcoef(factors[m].T), cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                    square=True, ax=ax, cbar_kws={"label": "Correlation"})
        ax.set_title(f"{m} Factor Correlations")
    plt.tight_layout()
    plt.savefig(ROOT / "results/figures/04_factor_correlations.png", dpi=150)
    plt.close(fig)
    return df


def risk_decomposition(X, factors, loadings, recon):
    N = X.shape[1]
    portfolios = {
        "Equal-Weighted": np.ones(N) / N,
        "Random": np.random.RandomState(42).dirichlet(np.ones(N) * 0.5),
        "Concentrated": np.concatenate([np.ones(10) / 10, np.zeros(N - 10)]),
    }
    B = dict(loadings)
    # VAE loadings via least-squares regression of returns on VAE factors.
    B["VAE"] = np.linalg.lstsq(factors["VAE"], X, rcond=None)[0].T
    Sigma = {m: np.cov(factors[m].T) for m in MODELS}
    D = {m: np.var(X - recon[m], axis=0) for m in MODELS}

    rows = []
    results = {}
    for pname, w in portfolios.items():
        results[pname] = {}
        for m in MODELS:
            d = factor_risk_decomposition(w=w, B=B[m], Sigma_f=Sigma[m], D=D[m])
            results[pname][m] = d
            rows.append({
                "Portfolio": pname, "Model": m,
                "Total Var": d["total_var"], "Factor Var": d["factor_var"],
                "Idiosync Var": d["idiosync_var"],
                "Factor %": 100 - d["idiosync_pct"], "Idiosync %": d["idiosync_pct"],
            })
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/tables/risk_decomposition_summary.csv", index=False)
    print("Risk decomposition:\n", df.round(4).to_string(index=False), "\n")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (pname, w) in zip(axes, portfolios.items()):
        fpct = [100 - results[pname][m]["idiosync_pct"] for m in MODELS]
        ipct = [results[pname][m]["idiosync_pct"] for m in MODELS]
        x = np.arange(len(MODELS))
        ax.bar(x, fpct, 0.6, label="Factor Risk", color="steelblue", edgecolor="black")
        ax.bar(x, ipct, 0.6, bottom=fpct, label="Idiosyncratic", color="coral", edgecolor="black")
        ax.set_title(pname, fontweight="bold"); ax.set_ylabel("Risk Attribution (%)")
        ax.set_xticks(x); ax.set_xticklabels(MODELS); ax.set_ylim([0, 100]); ax.legend()
        ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(ROOT / "results/figures/05_risk_attribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    port = "Concentrated"  # non-degenerate portfolio for per-factor view
    for idx, (ax, m) in enumerate(zip(axes, MODELS)):
        contrib = results[port][m]["factor_pct"]
        x = np.arange(1, len(contrib) + 1)
        ax.bar(x, contrib, color=f"C{idx}", edgecolor="black")
        ax.set_xlabel("Factor"); ax.set_ylabel("Risk Contribution (%)")
        ax.set_title(m, fontweight="bold"); ax.set_xticks(x); ax.grid(alpha=0.3, axis="y")
    fig.suptitle(f"Per-Factor Risk Contributions ({port} Portfolio)", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(ROOT / "results/figures/05_factor_contributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return df


def main():
    returns, X, factors, loadings, recon = load_everything()
    evaluation_summary(X, factors, recon)
    risk_decomposition(X, factors, loadings, recon)
    print("Regenerated tables and figures under results/")


if __name__ == "__main__":
    main()
