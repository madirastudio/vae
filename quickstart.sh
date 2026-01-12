#!/bin/bash

# Quickstart script for nonlinear-factor-risk-model
# Run this to set up everything and download sample data

set -e

echo "============================================================"
echo "Nonlinear Factor Risk Model - Quickstart"
echo "============================================================"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 not found. Please install Python 3.8+"
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
echo "✓ Found Python $PYTHON_VERSION"

# Setup environment
if [ ! -d "env" ]; then
    echo ""
    echo "Step 1: Creating virtual environment..."
    python3 -m venv env
    echo "✓ Virtual environment created"
else
    echo ""
    echo "✓ Virtual environment already exists"
fi

# Activate
echo ""
echo "Step 2: Activating environment..."
source env/bin/activate
echo "✓ Environment activated"

# Install packages
echo ""
echo "Step 3: Installing dependencies..."
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
echo "✓ Dependencies installed"

# Create directories
echo ""
echo "Step 4: Creating directory structure..."
mkdir -p data/raw data/processed results/figures results/tables scripts
echo "✓ Directories created"

# Download data
echo ""
echo "Step 5: Downloading sample data (Dow 30, 3 years)..."
echo "This may take 1-2 minutes..."
python scripts/download_data_simple.py

# Summary
echo ""
echo "============================================================"
echo "Setup complete! 🎉"
echo "============================================================"
echo ""
echo "Next steps:"
echo "  1. Activate environment:  source env/bin/activate"
echo "  2. Start Jupyter:         jupyter lab"
echo "  3. Run notebooks in order: 01 → 02 → 03 → 04 → 05"
echo ""
echo "For more options, see README.md"
echo ""