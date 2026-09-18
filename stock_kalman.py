#!/usr/bin/env python3
"""
Stock Price Kalman Filter
Uses Yahoo Finance API to fetch stock data and applies Kalman filtering
to project future prices. Compares Kalman output with SMA.
"""

import argparse
import sys
from datetime import datetime, timedelta
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pykalman import KalmanFilter


def fetch_stock_data(ticker, look_back_days):
    """Fetch stock data from Yahoo Finance."""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=look_back_days)
    
    print(f"Fetching data for {ticker} from {start_date.date()} to {end_date.date()}")
    
    try:
        stock_data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if stock_data.empty:
            print(f"No data found for ticker {ticker}")
            sys.exit(1)
        return stock_data
    except Exception as e:
        print(f"Error fetching data: {e}")
        sys.exit(1)


def calculate_sma(data, window=20):
    """Calculate Simple Moving Average."""
    return data['Close'].rolling(window=window).mean()


def predict_sma(sma, look_ahead_days):
    """Predict SMA values for future days using the last SMA value."""
    last_sma = sma.iloc[-1]
    # Simple prediction: SMA stays constant (conservative estimate)
    future_sma = np.full(look_ahead_days, last_sma)
    return future_sma


def apply_kalman_filter(data, look_ahead_days):
    """Apply Kalman filter to stock prices and project future values."""
    prices = data['Close'].values.reshape(-1, 1)
    
    # Initialize Kalman Filter
    # We'll use a simple 1D Kalman filter for price tracking
    kf = KalmanFilter(
        n_dim_obs=1,           # We observe 1 dimension (price)
        n_dim_state=2,         # State has 2 dimensions (price and velocity)
        initial_state_mean=[prices[0][0], 0],
        initial_state_covariance=np.ones((2, 2)),
        transition_matrices=np.array([[1, 1], [0, 1]]),  # State transition matrix
        observation_matrices=np.array([[1, 0]]),          # Observation matrix
        transition_covariance=np.eye(2) * 0.01,          # Process noise
        observation_covariance=np.eye(1) * 1.0            # Measurement noise
    )
    
    # Apply Kalman filter to historical data
    state_means, state_covs = kf.filter(prices)
    
    # Extract the price estimates (first dimension of state)
    kalman_prices = state_means[:, 0]
    
    # Project future values
    future_states = []
    current_state = state_means[-1]
    current_cov = state_covs[-1]
    
    for _ in range(look_ahead_days):
        # Predict next state
        current_state = np.dot(kf.transition_matrices, current_state)
        current_cov = np.dot(np.dot(kf.transition_matrices, current_cov), 
                            kf.transition_matrices.T) + kf.transition_covariance
        future_states.append(current_state[0])
    
    return kalman_prices, np.array(future_states)


def plot_results(data, sma, kalman_prices, future_predictions, future_sma, ticker, look_back_days, look_ahead_days, sma_window):
    """Plot stock prices, SMA, and Kalman filter results."""
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(14, 3.5))  # 4:1 aspect ratio (14/3.5 = 4)
    fig.patch.set_facecolor('black')  # The outer margin area
    plt.gca().set_facecolor('black')  # The actual plotting area
    
    # Create date range for historical data
    historical_dates = data.index
    
    # Create date range for future predictions
    last_date = historical_dates[-1]
    future_dates = pd.date_range(start=last_date + timedelta(days=1), 
                                 periods=look_ahead_days, freq='B')  # Business days
    
    # Plot historical prices
    plt.plot(historical_dates, data['Close'], label='Actual Price', alpha=0.7, color='blue')
    
    # Plot SMA
    plt.plot(historical_dates, sma, label=f'SMA ({sma_window} days)', alpha=0.7, color='orange')
    
    # Plot Kalman filter on historical data
    plt.plot(historical_dates, kalman_prices, label='Kalman Filter (Historical)', 
             alpha=0.9, color='green', linestyle='--')
    
    # Plot Kalman predictions
    plt.plot(future_dates, future_predictions, label='Kalman Filter (Prediction)', 
             alpha=0.9, color='red', linestyle='--', marker='o')
    
    # Plot SMA predictions
    plt.plot(future_dates, future_sma, label='SMA (Prediction)', 
             alpha=0.9, color='orange', linestyle='--', marker='s')
    

    
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.title(f'{ticker} Stock Price Analysis\nKalman Filter vs SMA (Look-back: {look_back_days} days, Look-ahead: {look_ahead_days} days)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description='Apply Kalman filter to stock prices and project future values.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--look-back', type=int, default=365, 
                       help='Number of days to look back for historical data')
    parser.add_argument('--look-ahead', type=int, default=30, 
                       help='Number of days to project into the future')
    parser.add_argument('--sma-window', type=int, default=20, 
                       help='Window size for Simple Moving Average')
    parser.add_argument('ticker', type=str, help='Stock ticker symbol (e.g., AAPL, GOOGL)')
    
    args = parser.parse_args()
    
    # Validate inputs
    if args.look_back <= 0:
        print("Error: look-back must be positive")
        sys.exit(1)
    
    if args.look_ahead <= 0:
        print("Error: look-ahead must be positive")
        sys.exit(1)
    
    if args.sma_window <= 0:
        print("Error: SMA window must be positive")
        sys.exit(1)
    
    # Fetch stock data
    stock_data = fetch_stock_data(args.ticker, args.look_back)
    
    # Calculate SMA
    sma = calculate_sma(stock_data, args.sma_window)
    
    # Predict SMA for future
    future_sma = predict_sma(sma, args.look_ahead)
    
    # Apply Kalman filter
    kalman_prices, future_predictions = apply_kalman_filter(stock_data, args.look_ahead)
    
    # Plot results
    plot_results(stock_data, sma, kalman_prices, future_predictions, future_sma,
                args.ticker, args.look_back, args.look_ahead, args.sma_window)
    
    # Print summary statistics
    print(f"\nSummary for {args.ticker}:")
    current_price = stock_data['Close'].iloc[-1]
    if hasattr(current_price, 'iloc'):
        current_price = current_price.iloc[0]
    print(f"Current Price: ${float(current_price):.2f}")
    print(f"Kalman Current Estimate: ${kalman_prices[-1]:.2f}")
    
    sma_value = sma.iloc[-1]
    if hasattr(sma_value, 'iloc'):
        sma_value = sma_value.iloc[0]
    print(f"SMA ({args.sma_window} days): ${float(sma_value):.2f}")
    print(f"Kalman Predicted Price in {args.look_ahead} days: ${future_predictions[-1]:.2f}")
    print(f"SMA Predicted Price in {args.look_ahead} days: ${future_sma[-1]:.2f}")


if __name__ == "__main__":
    main()