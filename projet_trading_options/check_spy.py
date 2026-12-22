import os
from core.data_provider import LSEProvider

def check_spy():
    api_key = os.environ.get("LSE_API_KEY", "fake")
    provider = LSEProvider(api_key=api_key)
    # Just check if we can fetch candles for SPY to see if it's supported
    df = provider.get_historical_ohlc("SPY", 10)
    print(f"SPY Candles supported: {not df.empty}")

if __name__ == "__main__":
    check_spy()
