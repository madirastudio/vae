"""
Conditional β-VAE for cross-sectional stock returns.

Model:
- Input: x_t ∈ R^N (cross-sectional returns on day t)
- Conditioning: c_t ∈ R^1 (market return = cross-sectional mean)
- Latent: z ∈ R^K (learned risk factors)

Encoder: q(z | x, c) = N(μ(x, c), σ²(x, c))
Decoder: p(x | z, c) = N(f(z, c), I)

Loss (computed in training):
- Reconstruction: Gaussian NLL
- Regularization: β * KL[q(z|x,c) || N(0,I)]
"""

import torch
import torch.nn as nn


class ConditionalBetaVAE(nn.Module):
    """
    Conditional β-VAE for learning latent risk factors.
    
    Architecture:
    - Encoder: [N+1] → [h1] → [h2] → [2K] (μ and logσ²)
    - Decoder: [K+1] → [h2] → [h1] → [N]
    - Activation: GELU
    - Normalization: LayerNorm after each hidden layer
    - Regularization: dropout after each hidden block

    The default hidden widths (128, 64) are deliberately modest relative to the
    ~2.8k training days available for a 50-asset panel. The earlier (512, 256)
    network had enough capacity to memorise the training window, which produced
    a strong in-sample R² but poor out-of-sample generalisation. A tighter
    encoder/decoder plus dropout keeps the model in the regime where the latent
    bottleneck — not memorisation — drives reconstruction.

    Parameters
    ----------
    input_dim : int
        Dimension of cross-sectional returns (N)
    latent_dim : int
        Dimension of latent factors (K)
    hidden_dims : tuple of int, optional
        Widths of the two hidden blocks (h1, h2). Defaults to (128, 64).
    dropout : float, optional
        Dropout probability applied after each hidden block. Defaults to 0.1.
    """

    def __init__(self, input_dim, latent_dim, hidden_dims=(128, 64), dropout=0.1):
        super().__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = dropout

        h1, h2 = self.hidden_dims

        # Encoder: [N+1] → [h1] → [h2]
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + 1, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Encoder output heads
        self.fc_mu = nn.Linear(h2, latent_dim)
        self.fc_logvar = nn.Linear(h2, latent_dim)

        # Decoder: [K+1] → [h2] → [h1] → [N]
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + 1, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h2, h1),
            nn.LayerNorm(h1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h1, input_dim)
        )
    
    def encode(self, x, c):
        """
        Encode returns to latent distribution parameters.
        
        Parameters
        ----------
        x : torch.Tensor, shape (batch, N)
            Cross-sectional returns
        c : torch.Tensor, shape (batch, 1)
            Conditioning variable (market return)
            
        Returns
        -------
        mu : torch.Tensor, shape (batch, K)
            Mean of latent distribution
        logvar : torch.Tensor, shape (batch, K)
            Log-variance of latent distribution
        """
        # Concatenate returns and conditioning
        xc = torch.cat([x, c], dim=1)
        
        # Pass through encoder
        h = self.encoder(xc)
        
        # Compute distribution parameters
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick: z = μ + σ * ε, ε ~ N(0, I)
        
        Parameters
        ----------
        mu : torch.Tensor, shape (batch, K)
            Mean of latent distribution
        logvar : torch.Tensor, shape (batch, K)
            Log-variance of latent distribution
            
        Returns
        -------
        z : torch.Tensor, shape (batch, K)
            Sampled latent factors
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
    
    def decode(self, z, c):
        """
        Decode latent factors to reconstructed returns.
        
        Parameters
        ----------
        z : torch.Tensor, shape (batch, K)
            Latent factors
        c : torch.Tensor, shape (batch, 1)
            Conditioning variable (market return)
            
        Returns
        -------
        x_recon : torch.Tensor, shape (batch, N)
            Reconstructed returns
        """
        # Concatenate latent and conditioning
        zc = torch.cat([z, c], dim=1)
        
        # Pass through decoder
        x_recon = self.decoder(zc)
        
        return x_recon
    
    def forward(self, x, c):
        """
        Full forward pass: encode → reparameterize → decode.
        
        Parameters
        ----------
        x : torch.Tensor, shape (batch, N)
            Cross-sectional returns
        c : torch.Tensor, shape (batch, 1)
            Conditioning variable (market return)
            
        Returns
        -------
        x_recon : torch.Tensor, shape (batch, N)
            Reconstructed returns
        mu : torch.Tensor, shape (batch, K)
            Latent distribution mean
        logvar : torch.Tensor, shape (batch, K)
            Latent distribution log-variance
        z : torch.Tensor, shape (batch, K)
            Sampled latent factors
        """
        # Encode
        mu, logvar = self.encode(x, c)
        
        # Sample latent
        z = self.reparameterize(mu, logvar)
        
        # Decode
        x_recon = self.decode(z, c)
        
        return x_recon, mu, logvar, z