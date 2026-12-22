import sys
from core.data_provider import LSEProvider
from app import analyze_asset

# Fake API key for testing structural issues without real LSE response
provider = LSEProvider("fake")
# Mock methods so it doesn't fail on network
provider.get_spot_price = lambda x: 100.0
provider.get_options_expirations = lambda x: ["2026-06-19"]
import pandas as pd
calls = pd.DataFrame({'strike': [90, 100, 110], 'oi': [100, 200, 100], 'price': [10.0, 5.0, 2.0], 'iv': [0.2, 0.2, 0.2]})
puts = pd.DataFrame({'strike': [90, 100, 110], 'oi': [100, 200, 100], 'price': [2.0, 5.0, 10.0], 'iv': [0.2, 0.2, 0.2]})
provider.get_options_chain = lambda x, y: (calls, puts)

try:
    res = analyze_asset(provider, "AAPL", 15.0)
    print("Analyze asset OK")
except Exception as e:
    import traceback
    traceback.print_exc()

try:
    from app import run_backtest
    import numpy as np
    
    def fake_returns(tickers, period_days):
        dates = pd.date_range(end=pd.Timestamp.today(), periods=period_days, freq='B')
        data = np.random.normal(0.0005, 0.01, (period_days, len(tickers)))
        return pd.DataFrame(data, index=dates, columns=tickers)
        
    provider.get_historical_returns = fake_returns
    metrics, fig = run_backtest(provider, ["AAPL", "MSFT"])
    print("Backtest OK")
except Exception as e:
    import traceback
    traceback.print_exc()
