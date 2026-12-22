import sys
from core.data_provider import LSEProvider
from app import run_backtest
import os

key = os.environ.get("LSE_API_KEY", "")
# Let's just mock the data provider to output random data and see if it's a logic bug in app.py
import pandas as pd
import numpy as np

dates = pd.date_range("2020-01-01", "2024-01-01", freq="B")
np.random.seed(42)
data = np.random.normal(0.0005, 0.015, (len(dates), 6))
returns = pd.DataFrame(data, index=dates, columns=["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "TLT"])

class MockProvider:
    def get_historical_returns(self, tickers, period_days):
        return returns[tickers].copy()

try:
    metrics, fig = run_backtest(MockProvider(), ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"])
    print(metrics)
except Exception as e:
    import traceback
    traceback.print_exc()
