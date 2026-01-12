# Nonlinear Latent Factor Risk Model

Industry-grade implementation comparing **PCA**, **Probabilistic PCA**, and **Conditional β-VAE** for learning latent risk factors from cross-sectional stock returns.

## Overview

This project implements and compares three approaches to factor-based risk modeling:

1. **PCA** - Standard principal component analysis via eigendecomposition
2. **PPCA** - Probabilistic PCA via EM algorithm (handles noise explicitly)
3. **Conditional β-VAE** - Nonlinear variational autoencoder conditioned on market returns

**Focus**: Risk decomposition, factor stability, and interpretability (NOT return prediction)

## Features

- ✅ Clean modular architecture (all logic in `src/`, notebooks only orchestrate)
- ✅ Industry-grade numerical stability and error handling
- ✅ CPU-only implementation (no GPU required)
- ✅ Comprehensive evaluation metrics (reconstruction, stability, conditioning)
- ✅ Portfolio risk attribution using linear factor models
- ✅ Extensive visualizations (scree plots, factor time series, risk decomposition)

## Quick Start

### 1. Setup Environment

```bash
chmod +x setup_env.sh
./setup_env.sh
source env/bin/activate
```

### 2. Download Data

**Option A: Simple (Recommended for testing)**
```bash
# Downloads Dow Jones 30 stocks (3 years)
python scripts/download_data_simple.py
```

**Option B: Custom**
```bash
# Specific tickers
python scripts/download_data.py --tickers AAPL MSFT GOOGL --start 2020-01-01 --end 2024-12-31

# S&P 500 sample (50 stocks)
python scripts/download_data.py --index SP500_SAMPLE --start 2020-01-01

# Full S&P 500 (takes ~5 minutes)
python scripts/download_data.py --index SP500 --start 2020-01-01 --max-stocks 100

# From file
python scripts/download_data.py --file my_tickers.txt --start 2020-01-01
```

### 3. Run Analysis

Execute notebooks in order:

```bash
jupyter lab
```

1. **01_data_prep.ipynb** - Load raw prices, compute returns, clean & standardize
2. **02_pca_ppca.ipynb** - Fit PCA and PPCA, visualize factors and loadings
3. **03_vae_training.ipynb** - Train Conditional β-VAE with KL annealing
4. **04_evaluation.ipynb** - Compare models on reconstruction, stability, conditioning
5. **05_risk_decomposition.ipynb** - Portfolio risk attribution analysis

## Directory Structure

```
nonlinear-factor-risk-model/
├── README.md
├── requirements.txt
├── setup_env.sh
├── data/
│   ├── raw/              # Downloaded CSV files (one per stock)
│   └── processed/        # Cleaned returns (parquet)
├── notebooks/            # Analysis notebooks (run in order)
│   ├── 01_data_prep.ipynb
│   ├── 02_pca_ppca.ipynb
│   ├── 03_vae_training.ipynb
│   ├── 04_evaluation.ipynb
│   └── 05_risk_decomposition.ipynb
├── scripts/              # Data download scripts
│   ├── download_data_simple.py
│   └── download_data.py
├── src/                  # Core modules (all logic here)
│   ├── data.py          # Data loading & preprocessing
│   ├── pca.py           # PCA & PPCA implementations
│   ├── vae.py           # Conditional β-VAE model
│   ├── train.py         # Training loop with KL annealing
│   ├── metrics.py       # Evaluation metrics
│   └── risk.py          # Portfolio risk decomposition
└── results/              # Outputs
    ├── figures/         # Plots
    ├── tables/          # CSV summaries
    └── *.parquet        # Saved factors/loadings/models
```

## Models

### PCA (Principal Component Analysis)
- Eigendecomposition of covariance matrix
- Optimal linear dimensionality reduction (L2 sense)
- Factors are orthogonal by construction

### PPCA (Probabilistic PCA)
- Generative model: `x = B·z + ε`, where `ε ~ N(0, σ²I)`
- EM algorithm for parameter estimation
- Explicitly models observation noise
- More robust to missing data

### Conditional β-VAE
- Encoder: `q(z|x,c) = N(μ(x,c), σ²(x,c))`
- Decoder: `p(x|z,c) = N(f(z,c), I)`
- Conditioning: `c = market_return` (cross-sectional mean)
- β-annealing for stability
- Architecture: [512, 256] → latent → [256, 512]

## Evaluation Metrics

1. **Reconstruction Error** - Mean squared error between original and reconstructed returns
2. **Explained Variance** - R² measure of model fit
3. **Factor Stability** - Rolling cosine similarity of factor covariances
4. **Condition Number** - Numerical stability of latent covariance matrix

## Risk Decomposition

Portfolio variance decomposition:
```
σ²_p = w'·(B·Σ_f·B' + D)·w
     = [factor risk] + [idiosyncratic risk]
```

Per-factor attribution shows which factors drive portfolio risk.

## Requirements

- Python 3.8+
- PyTorch 2.1+ (CPU only)
- NumPy, pandas, scipy
- matplotlib, seaborn
- yfinance (for data download)

See `requirements.txt` for exact versions.

## Data Format

Each CSV in `data/raw/` must have:
- Date index (parseable by pandas)
- Single column with adjusted close prices
- Filename = ticker symbol (e.g., `AAPL.csv`)

The pipeline handles:
- Forward-filling missing prices
- Log return computation
- Cross-sectional winsorization (1%/99%)
- Z-score standardization per day

## Example Results

After running all notebooks, you'll get:

**Figures** (in `results/figures/`):
- Scree plots showing variance explained by each factor
- Factor time series (first 3 components)
- Loading heatmaps (factor exposures by stock)
- Training curves (loss, reconstruction, KL divergence)
- Model comparison (MSE, R², stability, conditioning)
- Risk attribution by portfolio type

**Tables** (in `results/tables/`):
- `evaluation_summary.csv` - Model comparison metrics
- `risk_decomposition_summary.csv` - Portfolio risk breakdowns

**Saved Models**:
- `pca_factors.parquet`, `pca_loadings.parquet`
- `ppca_factors.parquet`, `ppca_loadings.parquet`
- `vae_factors.parquet`, `vae_model.pt`

## Notes

### Why CPU-only?
- Factor models don't require GPU for typical portfolio sizes (<1000 stocks)
- More accessible and reproducible
- Training VAE on 30-100 stocks completes in minutes

### Why no sklearn?
- Industry practice: understand and implement core algorithms
- Better control over numerical stability
- Educational value
- Pure NumPy/SciPy for linear models

### Data Considerations
- Minimum 2 years of data recommended
- Use liquid stocks (avoid delisted, penny stocks)
- Check for corporate actions (splits, dividends) - Yahoo adjusts automatically

## Troubleshooting

**Download fails**: Yahoo Finance occasionally rate-limits. Increase `--delay` parameter.

**NaN in returns**: Check for stocks with insufficient history. The cleaning pipeline drops days with <90% coverage.

**VAE training unstable**: Try smaller `beta_max` (e.g., 0.5) or more annealing epochs.

**Memory issues**: Reduce number of stocks or shorten time period.

## Citation

If you use this code in research, please cite:

```bibtex
@software{nonlinear_factor_risk,
  title={Nonlinear Latent Factor Risk Model},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/nonlinear-factor-risk-model}
}
```

## License

MIT License - See LICENSE file for details

## References

- Tipping & Bishop (1999) - "Probabilistic Principal Component Analysis"
- Higgins et al. (2017) - "β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework"
- Kingma & Welling (2014) - "Auto-Encoding Variational Bayes"