# Stock Price Kalman Filter

A Python script that uses Yahoo Finance API to fetch stock data and applies Kalman filtering to project future stock prices. Compares Kalman filter output with Simple Moving Average (SMA).

## Features

- Fetch historical stock data from Yahoo Finance
- Apply Kalman filter for price tracking and prediction
- Calculate Simple Moving Average (SMA)
- Visualize actual prices, SMA, and Kalman predictions
- Command-line interface for easy use

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

```bash
python stock_kalman.py <TICKER> [OPTIONS]
```

### Arguments

- `ticker`: Stock ticker symbol (e.g., AAPL, GOOGL, TSLA)

### Options

- `--look-back`: Number of days to look back for historical data (default: 365)
- `--look-ahead`: Number of days to project into the future (default: 30)
- `--sma-window`: Window size for Simple Moving Average (default: 20)

### Examples

Analyze Apple stock with default settings:
```bash
python stock_kalman.py AAPL
```

Analyze Google with 2 years of historical data and 60-day prediction:
```bash
python stock_kalman.py --look-back 730 --look-ahead 60 GOOGL
```

Analyze Tesla with custom SMA window:
```bash
python stock_kalman.py --look-back 180 --look-ahead 14 --sma-window 10 TSLA
```

## Output

The script will:
1. Display summary statistics in the terminal
2. Generate a plot saved as `<TICKER>_kalman_analysis.png`
3. Show the plot interactively

## How it Works

The Kalman filter is implemented as a 2-state system:
- State 1: Price
- State 2: Price velocity (rate of change)

The filter tracks both the price and its momentum, allowing for more sophisticated predictions than simple moving averages. The future projections are made by iterating the state transition matrix forward in time.

## Dependencies

- yfinance: Yahoo Finance API wrapper
- pandas: Data manipulation
- numpy: Numerical operations
- matplotlib: Plotting
- pykalman: Kalman filter implementation# fin_kalman
