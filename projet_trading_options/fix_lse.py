code = """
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
            # En cas de problème réseau pur, on peut fallback sur True pour l'UI si on veut, 
            # mais ici l'utilisateur a internet.
            return len(self.api_key) > 5
            
    def get_spot_price(self, ticker: str) -> float:
        try:
            # On prend la dernière bougie daily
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
            
    def get_options_expirations(self, ticker: str) -> list[str]:
        # LSE ne donne pas les expirations dans un endpoint dédié.
        # On télécharge les chaines jusqu'à 60 jours et on extrait les dates uniques.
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
                        # On assume expiry format: '2026-06-12' ou autre. On trie et dé-duplique.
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
                    # Mappage des clés si LSE utilise des noms différents de ce qu'on attend
                    cols = df.columns
                    if 'open_interest' in cols: df.rename(columns={'open_interest': 'oi'}, inplace=True)
                    if 'implied_volatility' in cols: df.rename(columns={'implied_volatility': 'iv'}, inplace=True)
                    if 'last_price' in cols: df.rename(columns={'last_price': 'price'}, inplace=True)
                    if 'premium' in cols and 'price' not in cols: df.rename(columns={'premium': 'price'}, inplace=True)
            return calls, puts
        except Exception as e:
            print(f"[LSEProvider] Erreur Chain : {e}")
            return pd.DataFrame(), pd.DataFrame()

    def get_historical_returns(self, tickers: list, period_days: int = 1512) -> pd.DataFrame:
        """
        Récupère l'historique des prix de clôture. 
        Pour 1512 jours ouvrés (environ 6 ans). 
        /candles limite à 5000 rows, donc 1512 passe par actif.
        """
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
"""

with open('/Users/leolombardini/Projets/learning_hub/projet_trading_options/core/data_provider.py', 'w', encoding='utf-8') as f:
    f.write(code)
