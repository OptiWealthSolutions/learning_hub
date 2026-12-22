import yfinance as yf

for ticker in ["AAPL", "AMZN", "NFLX"]:
    t = yf.Ticker(ticker)
    spot = t.history(period="1d")['Close'].iloc[-1] if not t.history(period="1d").empty else None
    opts = t.options
    print(f"\n--- {ticker} ---")
    print(f"Spot: {spot}")
    print(f"Expirations: {opts[:3] if opts else 'None'}")
    if opts:
        chain = t.option_chain(opts[0])
        calls = chain.calls
        print(f"Calls shape: {calls.shape}")
        if not calls.empty:
            print(f"Sample strikes: {calls['strike'].head().tolist()}")
            if 'openInterest' in calls.columns:
                print(f"Total OI in calls: {calls['openInterest'].sum()}")
            else:
                print("No openInterest column!")
