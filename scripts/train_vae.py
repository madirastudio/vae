"""
Train the Conditional β-VAE and export latent factors.

Standalone mirror of notebooks/3_vae_training.ipynb so the model can be
retrained and evaluated reproducibly from the command line. Trains on the
first 80% of days (chronological), early-stops on validation reconstruction,
saves the best weights to results/vae_model.pt and the encoder-mean factors
to results/vae_factors.parquet.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from src.vae import ConditionalBetaVAE
from src.train import train_vae

SEED = 42
LATENT_DIM = 10
SPLIT = 0.8


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    returns = pd.read_parquet(ROOT / "data/processed/returns.parquet")
    X = returns.fillna(0).values.astype(np.float32)
    C = returns.mean(axis=1).values.reshape(-1, 1).astype(np.float32)

    split_idx = int(SPLIT * len(X))
    X_train, X_val = X[:split_idx], X[split_idx:]
    C_train, C_val = C[:split_idx], C[split_idx:]
    print(f"Train: {X_train.shape}, Val: {X_val.shape}")

    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(C_train)),
        batch_size=64, shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(C_val)),
        batch_size=64, shuffle=False,
    )

    model = ConditionalBetaVAE(
        input_dim=X.shape[1], latent_dim=LATENT_DIM,
        hidden_dims=(128, 64), dropout=0.1,
    )
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    config = {
        'lr': 1e-3,
        'max_epochs': 200,
        'beta_max': 1.0,
        'anneal_mode': 'sigmoid',
        'patience': 25,
        'weight_decay': 1e-3,
        'save_path': str(ROOT / "results/vae_model.pt"),
        'device': 'cpu',
    }
    history = train_vae(model, train_loader, val_loader, config)
    print(f"Best epoch: {history['best_epoch'] + 1}")

    # Training-curves figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    be = history['best_epoch']
    axes[0, 0].plot(history['train_loss'], label='Train')
    axes[0, 0].plot(history['val_loss'], label='Val')
    axes[0, 0].set_title('Total Loss'); axes[0, 0].legend()
    axes[0, 1].plot(history['train_recon']); axes[0, 1].set_title('Reconstruction Loss')
    axes[1, 0].plot(history['train_kl']); axes[1, 0].set_title('KL Divergence')
    axes[1, 1].plot(history['val_loss'])
    axes[1, 1].set_title('Validation Loss (Early Stopping)')
    for ax in axes.flat:
        ax.axvline(be, color='r', linestyle='--', alpha=0.5)
        ax.set_xlabel('Epoch'); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(ROOT / "results/figures/03_training_curves.png", dpi=150)
    plt.close(fig)

    # Export encoder-mean factors over the full sample (deterministic).
    model.eval()
    with torch.no_grad():
        mu, _ = model.encode(torch.FloatTensor(X), torch.FloatTensor(C))
        Z_vae = mu.numpy()

    factors_df = pd.DataFrame(
        Z_vae, index=returns.index,
        columns=[f'Z{i + 1}' for i in range(LATENT_DIM)],
    )
    factors_df.to_parquet(ROOT / "results/vae_factors.parquet")
    print("Saved results/vae_model.pt and results/vae_factors.parquet")


if __name__ == "__main__":
    main()
