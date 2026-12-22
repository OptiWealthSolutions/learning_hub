import os
from core.data_provider import LSEProvider

def check_indices():
    api_key = os.environ.get("LSE_API_KEY", "fake")
    provider = LSEProvider(api_key=api_key)
    
    tickers_to_test = ["SPY", "QQQ", "^GSPC", "^NDX", "SPX", "NDX"]
    for t in tickers_to_test:
        df = provider.get_historical_ohlc(t, 10)
        print(f"Candles for {t}: {not df.empty}")
        
        try:
            spot = provider.get_spot_price(t)
            print(f"Spot for {t}: {spot}")
        except Exception as e:
            print(f"Spot for {t}: Error {e}")

if __name__ == "__main__":
    check_indices()
