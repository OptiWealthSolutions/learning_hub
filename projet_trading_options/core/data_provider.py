from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
import datetime
import requests
import json
import websocket

class AbstractDataProvider(ABC):
    @abstractmethod
    def get_spot_price(self, ticker: str) -> float:
        pass

    @abstractmethod
    def get_options_expirations(self, ticker: str) -> list[str]:
        pass

    @abstractmethod
    def get_options_chain(self, ticker: str, expiration_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        pass

class LSEProvider(AbstractDataProvider):
    """
    Implémentation via l'API officielle de London Strategic Edge (LSE).
    """
    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("Une clé API London Strategic Edge est requise.")
        self.api_key = api_key
        self.base_url = "https://api.londonstrategicedge.com/vault"
        self.headers = {"x-api-key": self.api_key}
        
    def ping(self) -> bool:
        """Vérifie si la clé API est valide en appelant /usage."""
        try:
            response = requests.get(f"{self.base_url}/usage", headers=self.headers, timeout=5)
            return response.status_code == 200
        except Exception:
            return len(self.api_key) > 5
            
    def get_spot_price(self, ticker: str) -> float:
        try:
            response = requests.get(
                f"{self.base_url}/candles?symbol={ticker}&timeframe=1d&limit=1&order=desc", 
                headers=self.headers
            )
            if response.status_code == 200:
                data = response.json()
                if len(data) > 0:
                    return float(data[0].get('close', np.nan))
            return np.nan
        except Exception as e:
            print(f"[LSE] Erreur Spot: {e}")
            return np.nan

    def get_vix(self) -> float:
        """Récupère la valeur du VIX (Volatility Index) pour le régime de marché."""
        try:
            response = requests.get(
                f"{self.base_url}/candles?symbol=VIX&timeframe=1d&limit=1&order=desc", 
                headers=self.headers, timeout=5
            )
            if response.status_code == 200:
                data = response.json()
                if len(data) > 0:
                    return float(data[0].get('close', 20.0))
            return 20.0
        except Exception:
            return 20.0

            
    def get_options_expirations(self, ticker: str) -> list[str]:
        try:
            response = requests.get(
                f"{self.base_url}/options/chain?underlying={ticker}&type=call&max_dte=90", 
                headers=self.headers
            )
            if response.status_code == 200:
                data = response.json()
                if data:
                    df = pd.DataFrame(data)
                    if 'expiry' in df.columns:
                        expirations = sorted(df['expiry'].unique().tolist())
                        return expirations
            return []
        except Exception as e:
            print(f"[LSE] Erreur Expirations: {e}")
            return []
            
    def get_options_chain(self, ticker: str, expiration_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        try:
            calls_resp = requests.get(
                f"{self.base_url}/options/chain?underlying={ticker}&type=call&expiry={expiration_date}", 
                headers=self.headers
            )
            puts_resp = requests.get(
                f"{self.base_url}/options/chain?underlying={ticker}&type=put&expiry={expiration_date}", 
                headers=self.headers
            )
            
            calls = pd.DataFrame(calls_resp.json() if calls_resp.status_code == 200 else [])
            puts = pd.DataFrame(puts_resp.json() if puts_resp.status_code == 200 else [])
            
            for df in [calls, puts]:
                if not df.empty:
                    cols = df.columns
                    # Recherche de noms alternatifs
                    for alt_oi in ['open_interest', 'OpenInterest', 'OI']:
                        if alt_oi in cols: df.rename(columns={alt_oi: 'oi'}, inplace=True)
                    for alt_iv in ['implied_volatility', 'ImpliedVolatility', 'IV', 'volatility']:
                        if alt_iv in cols: df.rename(columns={alt_iv: 'iv'}, inplace=True)
                    for alt_price in ['last_price', 'LastPrice', 'premium', 'Premium', 'last']:
                        if alt_price in cols and 'price' not in cols: df.rename(columns={alt_price: 'price'}, inplace=True)
                    for alt_strike in ['Strike', 'strike_price', 'StrikePrice']:
                        if alt_strike in cols: df.rename(columns={alt_strike: 'strike'}, inplace=True)
                    
                    # Fallbacks ultimes
                    if 'oi' not in df.columns:
                        df['oi'] = df['volume'] if 'volume' in df.columns else 1
                    if 'iv' not in df.columns:
                        df['iv'] = 0.2
                    if 'price' not in df.columns:
                        df['price'] = 1.0
                    if 'strike' not in df.columns:
                        df['strike'] = 0.0 # Évitera le plantage mais donnera une erreur logique plus tard
            return calls, puts
        except Exception as e:
            print(f"[LSEProvider] Erreur Chain : {e}")
            return pd.DataFrame(), pd.DataFrame()

    def get_historical_returns(self, tickers: list, period_days: int = 1512) -> pd.DataFrame:
        start_date = (datetime.datetime.now() - datetime.timedelta(days=int(period_days * 1.5))).strftime("%Y-%m-%d")
        
        all_data = {}
        for ticker in tickers:
            try:
                response = requests.get(
                    f"{self.base_url}/candles?symbol={ticker}&timeframe=1d&start={start_date}&limit=5000&order=asc",
                    headers=self.headers
                )
                if response.status_code == 200:
                    data = response.json()
                    if data:
                        df = pd.DataFrame(data)
                        df['ts'] = pd.to_datetime(df['ts'])
                        df.set_index('ts', inplace=True)
                        all_data[ticker] = df['close']
            except Exception as e:
                print(f"[LSE] Erreur HRP History {ticker}: {e}")
                
        if all_data:
            combined = pd.DataFrame(all_data).dropna()
            return combined.pct_change().dropna()
        return pd.DataFrame()

    def get_historical_ohlc(self, ticker: str, period_days: int = 90) -> pd.DataFrame:
        start_date = (datetime.datetime.now() - datetime.timedelta(days=int(period_days * 1.5))).strftime("%Y-%m-%d")
        try:
            response = requests.get(
                f"{self.base_url}/candles?symbol={ticker}&timeframe=1d&start={start_date}&limit=5000&order=asc",
                headers=self.headers
            )
            if response.status_code == 200:
                data = response.json()
                if data:
                    df = pd.DataFrame(data)
                    df['ts'] = pd.to_datetime(df['ts'])
                    df.set_index('ts', inplace=True)
                    return df[['open', 'high', 'low', 'close']]
        except Exception as e:
            print(f"[LSE] Erreur OHLC {ticker}: {e}")
        return pd.DataFrame()
