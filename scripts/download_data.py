"""
Usage:
    python scripts/download_data.py --tickers AAPL MSFT GOOGL --start 2020-01-01 --end 2024-12-31
    python scripts/download_data.py --index SP500 --start 2020-01-01
    python scripts/download_data.py --file tickers.txt --start 2020-01-01
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime
import time

import pandas as pd
import numpy as np

try:
    import yfinance as yf
except ImportError:
    print("yfinance not installed")
    sys.exit(1)

SP500_SAMPLE = [
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK-B', 'UNH', 'JNJ',
    'V', 'XOM', 'WMT', 'JPM', 'MA', 'PG', 'CVX', 'HD', 'MRK', 'ABBV',
    'PEP', 'KO', 'AVGO', 'COST', 'TMO', 'MCD', 'CSCO', 'ABT', 'ACN', 'DHR',
    'ADBE', 'TXN', 'NEE', 'WFC', 'COP', 'LIN', 'CMCSA', 'ORCL', 'NKE', 'AMD',
    'PM', 'DIS', 'UPS', 'BMY', 'RTX', 'QCOM', 'HON', 'IBM', 'INTC', 'AMGN'
]

"""
    getting the full s&p or else using the sample
"""
def get_sp500_tickers():
    try:
        url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
        tables = pd.read_html(url)
        df = tables[0]
        tickers = df['Symbol'].tolist()
        tickers = [t.replace('.', '-') for t in tickers]
        return tickers
    except Exception as e:
        print(f"Warning: Could not fetch S&P 500 list: {e}")
        return SP500_SAMPLE


def download_ticker(ticker, start_date, end_date, output_dir):
    """
    Download adjusted close prices for a single ticker.
    
    Parameters
    ----------
    ticker : str
        Stock ticker symbol
    start_date : str
        Start date (YYYY-MM-DD)
    end_date : str
        End date (YYYY-MM-DD)
    output_dir : Path
        Output directory
        
    Returns
    -------
    bool
        True if successful, False otherwise
    """
    try:
        # Download data
        data = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            progress=False,
            auto_adjust=False  # We'll use Adj Close explicitly
        )
        
        if data.empty:
            print(f"  ✗ {ticker}: No data available")
            return False
        
        # Extract adjusted close
        if 'Adj Close' in data.columns:
            prices = data[['Adj Close']].copy()
        elif 'Close' in data.columns:
            prices = data[['Close']].copy()
        else:
            print(f"  ✗ {ticker}: No price column found")
            return False
        
        prices.columns = ['AdjClose']
        
        # Remove timezone if present
        if prices.index.tz is not None:
            prices.index = prices.index.tz_localize(None)
        
        # Drop NaN
        prices = prices.dropna()
        
        if len(prices) < 100:
            print(f"  ✗ {ticker}: Insufficient data ({len(prices)} days)")
            return False
        
        # Save to CSV
        output_file = output_dir / f"{ticker}.csv"
        prices.to_csv(output_file)
        
        print(f"  ✓ {ticker}: {len(prices)} days ({prices.index[0].date()} to {prices.index[-1].date()})")
        return True
        
    except Exception as e:
        print(f"  ✗ {ticker}: Error - {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Download stock price data from Yahoo Finance",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Ticker selection
    ticker_group = parser.add_mutually_exclusive_group(required=True)
    ticker_group.add_argument(
        '--tickers',
        nargs='+',
        help='List of ticker symbols (e.g., AAPL MSFT GOOGL)'
    )
    ticker_group.add_argument(
        '--index',
        choices=['SP500', 'SP500_SAMPLE'],
        help='Download index constituents (SP500 or SP500_SAMPLE for 50 stocks)'
    )
    ticker_group.add_argument(
        '--file',
        type=str,
        help='Path to file with ticker symbols (one per line)'
    )
    
    # Date range
    parser.add_argument(
        '--start',
        type=str,
        required=True,
        help='Start date (YYYY-MM-DD)'
    )
    parser.add_argument(
        '--end',
        type=str,
        default=datetime.now().strftime('%Y-%m-%d'),
        help='End date (YYYY-MM-DD, default: today)'
    )
    
    # Output
    parser.add_argument(
        '--output',
        type=str,
        default='data/raw',
        help='Output directory (default: data/raw)'
    )
    
    # Options
    parser.add_argument(
        '--delay',
        type=float,
        default=0.5,
        help='Delay between downloads in seconds (default: 0.5)'
    )
    parser.add_argument(
        '--max-stocks',
        type=int,
        default=None,
        help='Maximum number of stocks to download'
    )
    
    args = parser.parse_args()
    
    # Validate dates
    try:
        datetime.strptime(args.start, '%Y-%m-%d')
        datetime.strptime(args.end, '%Y-%m-%d')
    except ValueError:
        print("Error: Invalid date format. Use YYYY-MM-DD")
        sys.exit(1)
    
    # Get ticker list
    if args.tickers:
        tickers = args.tickers
    elif args.index == 'SP500':
        print("Fetching S&P 500 constituents...")
        tickers = get_sp500_tickers()
    elif args.index == 'SP500_SAMPLE':
        tickers = SP500_SAMPLE
    elif args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"Error: File not found: {args.file}")
            sys.exit(1)
        with open(file_path, 'r') as f:
            tickers = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    
    # Apply max stocks limit
    if args.max_stocks:
        tickers = tickers[:args.max_stocks]
    
    print(f"\nDownloading {len(tickers)} stocks from {args.start} to {args.end}")
    print(f"Output directory: {args.output}\n")
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Download each ticker
    successful = 0
    failed = 0
    
    for i, ticker in enumerate(tickers, 1):
        print(f"[{i}/{len(tickers)}]", end=" ")
        
        if download_ticker(ticker, args.start, args.end, output_dir):
            successful += 1
        else:
            failed += 1
        
        # Rate limiting
        if i < len(tickers):
            time.sleep(args.delay)
    
    # Summary
    print(f"\n{'='*60}")
    print(f"Download complete!")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"  Total: {len(tickers)}")
    print(f"{'='*60}")
    
    # Save ticker list
    ticker_list_file = output_dir / '_ticker_list.txt'
    with open(ticker_list_file, 'w') as f:
        f.write(f"# Downloaded on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Date range: {args.start} to {args.end}\n")
        f.write(f"# Successful: {successful}/{len(tickers)}\n\n")
        for ticker in sorted(tickers):
            csv_file = output_dir / f"{ticker}.csv"
            if csv_file.exists():
                f.write(f"{ticker}\n")
    
    print(f"\nTicker list saved to: {ticker_list_file}")


if __name__ == '__main__':
    main()