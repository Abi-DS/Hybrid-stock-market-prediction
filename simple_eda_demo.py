#!/usr/bin/env python
# Simple EDA Demo for Stock Market Data

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

print('🚀 Running Simplified EDA Demo...')

# Create sample data for demonstration
dates = pd.date_range('2023-01-01', '2024-01-01', freq='D')
np.random.seed(42)

# Generate realistic stock data
price = 100
prices = []
for i in range(len(dates)):
    price += np.random.normal(0, 2)
    prices.append(max(price, 50))  # Ensure positive prices

data = pd.DataFrame({
    'Date': dates,
    'Close': prices,
    'Open': [p + np.random.normal(0, 1) for p in prices],
    'High': [p + abs(np.random.normal(0, 2)) for p in prices],
    'Low': [p - abs(np.random.normal(0, 2)) for p in prices],
    'Volume': np.random.randint(1000000, 5000000, len(dates))
})

# Calculate returns and volatility
data['Returns'] = data['Close'].pct_change()
data['Volatility'] = data['Returns'].rolling(20).std()

print(f'📊 Dataset created: {data.shape[0]} rows × {data.shape[1]} columns')
print(f'📅 Date range: {data["Date"].min()} to {data["Date"].max()}')
print(f'💰 Price range: {data["Close"].min():.2f} to {data["Close"].max():.2f}')

# Create visualizations
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle('Stock Market Data Analysis Demo', fontsize=16, fontweight='bold')

# Price over time
axes[0,0].plot(data['Date'], data['Close'], linewidth=2, color='blue', alpha=0.8)
axes[0,0].set_title('Stock Price Over Time')
axes[0,0].set_xlabel('Date')
axes[0,0].set_ylabel('Close Price')
axes[0,0].grid(True, alpha=0.3)

# Returns distribution
returns = data['Returns'].dropna()
axes[0,1].hist(returns, bins=30, alpha=0.7, color='green', edgecolor='black')
axes[0,1].set_title('Returns Distribution')
axes[0,1].set_xlabel('Daily Returns')
axes[0,1].set_ylabel('Frequency')
axes[0,1].grid(True, alpha=0.3)

# Volatility over time
axes[1,0].plot(data['Date'], data['Volatility'], linewidth=2, color='red', alpha=0.8)
axes[1,0].set_title('Volatility Over Time')
axes[1,0].set_xlabel('Date')
axes[1,0].set_ylabel('Volatility (20-day rolling)')
axes[1,0].grid(True, alpha=0.3)

# Volume over time
axes[1,1].plot(data['Date'], data['Volume'], linewidth=2, color='orange', alpha=0.8)
axes[1,1].set_title('Trading Volume Over Time')
axes[1,1].set_xlabel('Date')
axes[1,1].set_ylabel('Volume')
axes[1,1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('eda_demo_results.png', dpi=300, bbox_inches='tight')
plt.show()

# Calculate basic statistics
print('\n📊 Basic Statistics:')
print(f'Mean Return: {data["Returns"].mean():.4f}')
print(f'Return Std: {data["Returns"].std():.4f}')
print(f'Mean Volatility: {data["Volatility"].mean():.4f}')
print(f'Max Drawdown: {((data["Close"] / data["Close"].cummax()) - 1).min():.4f}')

print('\n✅ EDA Demo completed successfully!')
print('📈 Charts saved as eda_demo_results.png')

