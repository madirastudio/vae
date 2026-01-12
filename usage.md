# Usage Guide

Complete guide to running the Nonlinear Factor Risk Model project.

## Complete Workflow

### Option 1: Quickstart (Recommended for First Time)

```bash
# Make scripts executable
chmod +x quickstart.sh setup_env.sh

# Run complete setup + data download
./quickstart.sh

# Start Jupyter
source env/bin/activate
jupyter lab
```

This will:
1. Create virtual environment
2. Install all dependencies
3. Download Dow Jones 30 stocks (3 years)
4. Set up directory structure

### Option 2: Step-by-Step

```bash
# 1. Setup environment
./setup_env.sh
source env/bin/activate

# 2. Download data
python scripts/download_data_simple.py

# 3. Run analysis
jupyter lab
# Execute notebooks 01 → 02 → 03 → 04 → 05
```

---

## Data Download Options

### Simple (Testing/Demo)
```bash
# Dow Jones 30, 3 years - Takes ~30 seconds
python scripts/download_data_simple.py
```

### Custom Tickers
```bash
# Specific stocks
python scripts/download_data.py \
  --tickers AAPL MSFT GOOGL AMZN TSLA \
  --start 2020-01-01 \
  --end 2024-12-31

# 5-year period
python scripts/download_data.py \
  --tickers AAPL MSFT \
  --start 2019-01-01
```

### Index Constituents
```bash
# S&P 500 sample (50 stocks) - Takes ~1 minute
python scripts/download_data.py \
  --index SP500_SAMPLE \
  --start 2020-01-01

# Full S&P 500 (first 100) - Takes ~2 minutes
python scripts/download_data.py \
  --index SP500 \
  --start 2020-01-01 \
  --max-stocks 100

# Full S&P 500 (all ~500) - Takes ~5 minutes
python scripts/download_data.py \
  --index SP500 \
  --start 2020-01-01
```

### From File
```bash
# Use provided example (60 stocks across sectors)
python scripts/download_data.py \
  --file tickers_example.txt \
  --start 2020-01-01

# Or create your own ticker list (one per line)
cat > my_tickers.txt << EOF
AAPL
MSFT
GOOGL
EOF

python scripts/download_data.py \
  --file my_tickers.txt \
  --start 2020-01-01
```

### Advanced Options
```bash
# Custom output directory
python scripts/download_data.py \
  --tickers AAPL MSFT \
  --start 2020-01-01 \
  --output my_data/

# Slower download (avoid rate limiting)
python scripts/download_data.py \
  --index SP500 \
  --start 2020-01-01 \
  --delay 1.0 \
  --max-stocks 50
```

---

## Notebook Workflow

### 01_data_prep.ipynb
**Purpose**: Load raw prices, compute returns, clean data

**Outputs**:
- `data/processed/returns.parquet` - Cleaned standardized returns
- `results/figures/01_missing_data.png`
- `results/figures/01_return_distributions.png`

**Key Parameters** (edit in notebook):
```python
winsor_pct = 0.01      # Winsorization percentile (1%/99%)
min_obs_frac = 0.9     # Min 90% cross-sectional coverage
```

**What it does**:
1. Loads CSV files from `data/raw/`
2. Forward-fills missing prices
3. Computes log returns
4. Drops days with <90% coverage
5. Winsorizes outliers cross-sectionally
6. Z-score standardizes per day

---

### 02_pca_ppca.ipynb
**Purpose**: Fit linear factor models

**Outputs**:
- `results/pca_factors.parquet` - PCA factor returns
- `results/pca_loadings.parquet` - PCA factor loadings
- `results/ppca_factors.parquet` - PPCA factor returns
- `results/ppca_loadings.parquet` - PPCA factor loadings
- Multiple figures (scree plots, time series, heatmaps)

**Key Parameters**:
```python
n_factors = 10         # Number of factors to extract
max_iter = 500         # Max EM iterations for PPCA
tol = 1e-6            # PPCA convergence tolerance
```

**What it does**:
1. Fits PCA via eigendecomposition
2. Fits PPCA via EM algorithm
3. Visualizes variance explained
4. Plots factor time series
5. Shows loading heatmaps

---

### 03_vae_training.ipynb
**Purpose**: Train nonlinear conditional VAE

**Outputs**:
- `results/vae_factors.parquet` - VAE latent factors
- `results/vae_model.pt` - Trained PyTorch model
- `results/figures/03_training_curves.png`

**Key Parameters**:
```python
latent_dim = 10        # Number of latent factors
lr = 1e-3             # Learning rate
max_epochs = 200      # Maximum training epochs
beta_max = 1.0        # KL weight (try 0.5 if unstable)
patience = 20         # Early stopping patience
batch_size = 64       # Training batch size
```

**What it does**:
1. Creates market return conditioning variable
2. Splits data 80/20 train/val
3. Trains Conditional β-VAE with:
   - Linear KL annealing
   - Early stopping on validation loss
   - Reconstruction + KL divergence loss
4. Extracts deterministic factors (encoder mean)

**Training Tips**:
- Typical training: 50-100 epochs
- If loss oscillates: reduce `beta_max` to 0.5
- If underfitting: increase `max_epochs` or `latent_dim`
- CPU training time: 2-5 minutes for 30 stocks

---

### 04_evaluation.ipynb
**Purpose**: Compare all models

**Outputs**:
- `results/tables/evaluation_summary.csv`
- Multiple comparison figures

**Metrics**:
1. **MSE** - Reconstruction error (lower is better)
2. **R²** - Explained variance (higher is better)
3. **Stability** - Factor consistency over time (higher is better)
4. **Condition Number** - Numerical stability (lower is better)

**What to look for**:
- PCA typically has lowest MSE (optimal linear reconstruction)
- VAE may have higher MSE but better stability
- PPCA balances between PCA and VAE
- Check factor correlations for interpretability

---

### 05_risk_decomposition.ipynb
**Purpose**: Portfolio risk attribution

**Outputs**:
- `results/tables/risk_decomposition_summary.csv`
- Risk attribution visualizations
- Per-factor contribution plots

**Portfolios Analyzed**:
1. **Equal-Weighted** - Uniform 1/N weights
2. **Random** - Concentrated via Dirichlet sampling
3. **Concentrated** - Top-10 stocks only

**What it shows**:
- Total portfolio variance
- Factor risk contribution (%)
- Idiosyncratic risk contribution (%)
- Per-factor risk breakdown

**Interpretation**:
- High factor % → systematic risk dominates
- High idiosyncratic % → diversification opportunity
- Compare across models to see stability

---

## Common Workflows

### Quick Test (10 minutes)
```bash
./quickstart.sh                    # Setup + download 30 stocks
source env/bin/activate
jupyter lab                        # Run all 5 notebooks
```

### Production Run (30 minutes)
```bash
# 1. Setup
./setup_env.sh
source env/bin/activate

# 2. Download 100 stocks
python scripts/download_data.py \
  --index SP500 \
  --start 2019-01-01 \
  --max-stocks 100

# 3. Run analysis
jupyter lab  # Execute all notebooks

# 4. Results in results/figures/ and results/tables/
```

### Custom Universe
```bash
# 1. Create your ticker list
cat > my_universe.txt << EOF
# Large cap tech
AAPL
MSFT
GOOGL
# Add your stocks...
EOF

# 2. Download
python scripts/download_data.py \
  --file my_universe.txt \
  --start 2020-01-01

# 3. Run analysis
jupyter lab
```

---

## Customization

### Change Number of Factors
Edit in notebooks 02, 03:
```python
# Notebook 02
n_factors = 5  # Instead of 10

# Notebook 03
latent_dim = 5  # Must match above
```

### Longer/Shorter History
```bash
# More history (5 years)
python scripts/download_data.py \
  --tickers AAPL MSFT \
  --start 2019-01-01

# Less history (1 year)
python scripts/download_data.py \
  --tickers AAPL MSFT \
  --start 2023-01-01
```

### Different VAE Architecture
Edit `src/vae.py`:
```python
# Encoder: larger network
self.encoder = nn.Sequential(
    nn.Linear(input_dim + 1, 1024),  # 512 → 1024
    nn.LayerNorm(1024),
    nn.GELU(),
    nn.Linear(1024, 512),            # Add layer
    nn.LayerNorm(512),
    nn.GELU()
)
```

### Change Training Settings
Edit notebook 03:
```python
config = {
    'lr': 5e-4,           # Lower learning rate
    'max_epochs': 300,    # More epochs
    'beta_max': 0.5,      # Less KL weight
    'patience': 30,       # More patience
}
```

---

## Troubleshooting

### Download Issues

**Problem**: "No data available" for ticker
```bash
# Check if ticker is correct
python -c "import yfinance as yf; print(yf.Ticker('AAPL').info['symbol'])"

# Try different date range
python scripts/download_data.py --tickers XYZ --start 2022-01-01
```

**Problem**: Rate limiting
```bash
# Add delay between requests
python scripts/download_data.py \
  --index SP500_SAMPLE \
  --start 2020-01-01 \
  --delay 2.0  # 2 seconds between downloads
```

### Notebook Errors

**Problem**: "Module not found"
```bash
# Ensure environment is activated
source env/bin/activate

# Reinstall packages
pip install -r requirements.txt
```

**Problem**: "No such file: data/processed/returns.parquet"
```bash
# Run notebooks in order
# Must run 01_data_prep.ipynb first
```

**Problem**: "Insufficient data"
```bash
# In notebook 01, reduce min_obs_frac
min_obs_frac = 0.8  # Instead of 0.9
```

### Training Issues

**Problem**: VAE loss not decreasing
```python
# In notebook 03, try:
config['lr'] = 5e-4        # Lower learning rate
config['beta_max'] = 0.3   # Lower KL weight
```

**Problem**: VAE overfitting
```python
# Add more regularization
config['beta_max'] = 2.0   # Higher KL weight
```

**Problem**: Memory error
```bash
# Reduce batch size in notebook 03
batch_size = 32  # Instead of 64

# Or reduce number of stocks
python scripts/download_data.py --index SP500_SAMPLE --max-stocks 30
```

---

## Performance Notes

### Timing Benchmarks (on typical laptop)

| Task | 30 Stocks | 100 Stocks | 500 Stocks |
|------|-----------|------------|------------|
| Download | 30s | 2m | 8m |
| 01_data_prep | <10s | 20s | 2m |
| 02_pca_ppca | <10s | 30s | 5m |
| 03_vae_training | 2m | 5m | 20m |
| 04_evaluation | 10s | 30s | 2m |
| 05_risk_decomp | <10s | 20s | 1m |

### Memory Requirements

| Stocks | Time Period | Peak Memory |
|--------|-------------|-------------|
| 30 | 3 years | ~500 MB |
| 100 | 3 years | ~1 GB |
| 500 | 3 years | ~3 GB |

---

## Next Steps

After running the full pipeline:

1. **Analyze Results**
   - Check `results/tables/evaluation_summary.csv`
   - Review all figures in `results/figures/`

2. **Experiment**
   - Try different numbers of factors
   - Test various β values in VAE
   - Add more stocks or sectors

3. **Extend**
   - Implement factor timing strategies
   - Add transaction costs to risk model
   - Test on different time periods
   - Compare to Fama-French factors

4. **Export**
   - Use saved factors for backtesting
   - Export loadings for portfolio construction
   - Share visualizations in reports