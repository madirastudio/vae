"""
Training loop for Conditional β-VAE with KL annealing and early stopping.

Loss function:
- L = E[||x - x_recon||²] + β(t) * KL[q(z|x,c) || N(0,I)]
- KL divergence: 0.5 * Σ(1 + logσ² - μ² - σ²)
- β(t) annealed from 0 to β_max over training
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path


def kl_anneal(step, total_steps, beta_max, mode="linear"):
    """
    KL annealing schedule for β parameter.
    
    Linear: β = β_max * min(step / total_steps, 1)
    Sigmoid: β = β_max / (1 + exp(-k * (step - t0)))
    
    Parameters
    ----------
    step : int
        Current training step
    total_steps : int
        Total steps for full annealing
    beta_max : float
        Maximum β value
    mode : str
        Annealing mode: "linear" or "sigmoid"
        
    Returns
    -------
    float
        Current β value
    """
    if mode == "linear":
        return beta_max * min(step / total_steps, 1.0)
    
    elif mode == "sigmoid":
        # Sigmoid centered at 50% of annealing period
        # Steepness k chosen so sigmoid ~0.01 at start, ~0.99 at end
        t0 = total_steps / 2
        k = 10 / total_steps
        return beta_max / (1 + np.exp(-k * (step - t0)))
    
    else:
        raise ValueError(f"Unknown annealing mode: {mode}")


def train_vae(model, train_loader, val_loader, config):
    """
    Train Conditional β-VAE with early stopping.
    
    Loss:
    - Reconstruction: MSE (Gaussian NLL with σ=1)
    - KL: 0.5 * Σ(1 + logσ² - μ² - σ²)
    - Total: recon_loss + β(t) * kl_loss
    
    Parameters
    ----------
    model : ConditionalBetaVAE
        Model to train
    train_loader : DataLoader
        Training data iterator yielding (x, c) batches
    val_loader : DataLoader
        Validation data iterator
    config : dict
        Configuration with keys:
        - lr : float
        - max_epochs : int
        - beta_max : float
        - anneal_mode : str ("linear" or "sigmoid")
        - patience : int (for early stopping)
        - save_path : str or Path
        - device : str ("cpu" or "cuda")
        
    Returns
    -------
    dict
        Training history with keys:
        - train_loss : list of epoch losses
        - val_loss : list of validation losses
        - train_recon : list of reconstruction losses
        - train_kl : list of KL losses
        - best_epoch : int
    """
    # Setup
    device = config.get('device', 'cpu')
    model = model.to(device)
    
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config.get('weight_decay', 0.0)
    )
    
    # Compute total training steps for annealing
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * config['max_epochs']
    
    # Early stopping
    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None
    best_epoch = 0
    
    # History
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_recon': [],
        'train_kl': []
    }
    
    global_step = 0
    
    for epoch in range(config['max_epochs']):
        # Training
        model.train()
        train_losses = []
        train_recons = []
        train_kls = []
        
        for x, c in train_loader:
            x = x.to(device)
            c = c.to(device)
            
            # Forward pass
            x_recon, mu, logvar, z = model(x, c)
            
            # Reconstruction loss (MSE)
            recon_loss = nn.functional.mse_loss(x_recon, x, reduction='sum') / x.size(0)
            
            # KL divergence: -0.5 * Σ(1 + logσ² - μ² - σ²)
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
            
            # Total loss with annealing
            beta = kl_anneal(global_step, total_steps, config['beta_max'], 
                           config.get('anneal_mode', 'linear'))
            loss = recon_loss + beta * kl_loss
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_losses.append(loss.item())
            train_recons.append(recon_loss.item())
            train_kls.append(kl_loss.item())
            
            global_step += 1
        
        # Validation
        model.eval()
        val_losses = []
        
        with torch.no_grad():
            for x, c in val_loader:
                x = x.to(device)
                c = c.to(device)
                
                x_recon, mu, logvar, z = model(x, c)
                
                # Use reconstruction loss only for validation
                recon_loss = nn.functional.mse_loss(x_recon, x, reduction='sum') / x.size(0)
                val_losses.append(recon_loss.item())
        
        # Record history
        epoch_train_loss = np.mean(train_losses)
        epoch_val_loss = np.mean(val_losses)
        epoch_train_recon = np.mean(train_recons)
        epoch_train_kl = np.mean(train_kls)
        
        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['train_recon'].append(epoch_train_recon)
        history['train_kl'].append(epoch_train_kl)
        
        print(f"Epoch {epoch+1}/{config['max_epochs']}: "
              f"Train={epoch_train_loss:.4f}, Val={epoch_val_loss:.4f}, "
              f"Recon={epoch_train_recon:.4f}, KL={epoch_train_kl:.4f}, "
              f"β={beta:.4f}")
        
        # Early stopping check
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_state = model.state_dict().copy()
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= config['patience']:
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)
        
        # Save best model
        save_path = Path(config['save_path'])
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_path)
        print(f"Best model saved to {save_path} (epoch {best_epoch+1})")
    
    history['best_epoch'] = best_epoch
    
    return history