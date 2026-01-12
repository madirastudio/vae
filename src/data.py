"""
Data loading and preprocessing for cross-sectional stock returns.

Functions handle loading raw price data, computing log returns,
cleaning, winsorization, and standardization for factor modeling.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def load_prices(path):
    """
    Load adjusted close prices from CSV files.
    
    Each CSV file should have:
    - Date index (parseable by pandas)
    - Single column with adjusted close prices
    
    Parameters
    ----------
    path : str or Path
        Directory containing CSV files with price data
        
    Returns
    -------
    pd.DataFrame
        DataFrame with Date index and columns for each stock
        Column names derived from filenames (without .csv extension)
    """
    path = Path(path)
    csv_files = sorted(path.glob("*.csv"))
    
    if not csv_files:
        raise ValueError(f"No CSV files found in {path}")
    
    prices_dict = {}
    for csv_file in csv_files:
        ticker = csv_file.stem
        df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
        
        if df.shape[1] != 1:
            raise ValueError(f"{csv_file.name} must have exactly one price column")
        
        prices_dict[ticker] = df.iloc[:, 0]
    
    prices = pd.DataFrame(prices_dict)
    prices.index.name = "Date"
    prices = prices.sort_index()
    
    # Forward fill missing prices (e.g., holidays, weekends)
    prices = prices.ffill()
    
    return prices


def compute_returns(prices):
    """
    Compute log returns from prices.
    
    Parameters
    ----------
    prices : pd.DataFrame
        DataFrame with Date index and price columns
        
    Returns
    -------
    pd.DataFrame
        Log returns: log(P_t / P_{t-1})
        First row will be NaN and is dropped
    """
    log_prices = np.log(prices)
    returns = log_prices.diff()
    return returns.iloc[1:]


def clean_returns(returns, winsor_pct=0.01, min_obs_frac=0.9):
    """
    Clean returns with winsorization and standardization.
    
    Steps:
    1. Drop days with insufficient cross-sectional coverage
    2. Winsorize returns cross-sectionally per day
    3. Cross-sectional z-score standardization per day
    
    Parameters
    ----------
    returns : pd.DataFrame
        Raw returns with Date index and stock columns
    winsor_pct : float
        Percentile for winsorization (e.g., 0.01 for 1%/99%)
    min_obs_frac : float
        Minimum fraction of non-NaN observations required per day
        
    Returns
    -------
    pd.DataFrame
        Cleaned and standardized returns
    """
    # Drop days with insufficient coverage
    min_obs = int(min_obs_frac * returns.shape[1])
    valid_days = returns.notna().sum(axis=1) >= min_obs
    returns_clean = returns[valid_days].copy()
    
    if returns_clean.empty:
        raise ValueError("No days meet minimum observation threshold")
    
    # Winsorize cross-sectionally per day
    lower = winsor_pct
    upper = 1.0 - winsor_pct
    
    def winsorize_row(row):
        valid = row.dropna()
        if len(valid) == 0:
            return row
        lower_bound = valid.quantile(lower)
        upper_bound = valid.quantile(upper)
        return row.clip(lower=lower_bound, upper=upper_bound)
    
    returns_wins = returns_clean.apply(winsorize_row, axis=1)
    
    # Cross-sectional z-score standardization per day
    def standardize_row(row):
        valid = row.dropna()
        if len(valid) < 2:
            return row
        mean = valid.mean()
        std = valid.std()
        if std == 0:
            return row - mean
        return (row - mean) / std
    
    returns_std = returns_wins.apply(standardize_row, axis=1)
    
    return returns_std


def save_returns(returns, path):
    """
    Save processed returns to parquet format.
    
    Parameters
    ----------
    returns : pd.DataFrame
        Processed returns
    path : str or Path
        Output file path (should end in .parquet)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    returns.to_parquet(path, index=True)