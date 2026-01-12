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
    - Encoder: [N+1] → [512] → [256] → [2K] (μ and logσ²)
    - Decoder: [K+1] → [256] → [512] → [N]
    - Activation: GELU
    - Normalization: LayerNorm after each hidden layer
    
    Parameters
    ----------
    input_dim : int
        Dimension of cross-sectional returns (N)
    latent_dim : int
        Dimension of latent factors (K)
    """
    
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Encoder: [N+1] → [512] → [256]
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + 1, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU()
        )
        
        # Encoder output heads
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)
        
        # Decoder: [K+1] → [256] → [512] → [N]
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + 1, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, input_dim)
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