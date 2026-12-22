import numpy as np
from scipy.stats import norm
from abc import ABC, abstractmethod

class PricingEngine(ABC):
    @abstractmethod
    def price(self, S, K, T, r, sigma, option_type='call'):
        pass

class BlackScholesEngine(PricingEngine):
    def price(self, S, K, T, r, sigma, option_type='call'):
        if T <= 0:
            if option_type == 'call': return np.maximum(S - K, 0)
            else: return np.maximum(K - S, 0)
            
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        if option_type == 'call':
            return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        elif option_type == 'put':
            return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        else:
            raise ValueError("option_type doit être 'call' ou 'put'")
            
    def greeks(self, S, K, T, r, sigma, option_type='call'):
        if T <= 0:
            return {'delta': 0, 'gamma': 0, 'theta': 0, 'vega': 0, 'rho': 0}
            
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        if option_type == 'call':
            delta = norm.cdf(d1)
        else:
            delta = norm.cdf(d1) - 1
            
        gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
        
        if option_type == 'call':
            theta = (- (S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) 
                     - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
        else:
            theta = (- (S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) 
                     + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
                     
        vega = S * norm.pdf(d1) * np.sqrt(T) / 100
        
        if option_type == 'call':
            rho = K * T * np.exp(-r * T) * norm.cdf(d2) / 100
        else:
            rho = -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100
            
        return {'delta': delta, 'gamma': gamma, 'theta': theta, 'vega': vega, 'rho': rho}

class BinomialTreeEngine(PricingEngine):
    def price(self, S, K, T, r, sigma, option_type='call', steps=100, is_american=False):
        if T <= 0:
            if option_type == 'call': return np.maximum(S - K, 0)
            else: return np.maximum(K - S, 0)
            
        dt = T / steps
        u = np.exp(sigma * np.sqrt(dt))
        d = 1 / u
        p = (np.exp(r * dt) - d) / (u - d)
        
        # Initialiser l'arbre des prix
        prices = np.zeros(steps + 1)
        for i in range(steps + 1):
            prices[i] = S * (u ** (steps - i)) * (d ** i)
            
        # Initialiser les payoffs finaux
        if option_type == 'call':
            values = np.maximum(prices - K, 0)
        else:
            values = np.maximum(K - prices, 0)
            
        # Remonter l'arbre
        for j in range(steps - 1, -1, -1):
            for i in range(j + 1):
                prices[i] = prices[i] / u # Prix au noeud (j, i)
                hold_value = np.exp(-r * dt) * (p * values[i] + (1 - p) * values[i + 1])
                if is_american:
                    exercise_value = prices[i] - K if option_type == 'call' else K - prices[i]
                    values[i] = max(hold_value, exercise_value)
                else:
                    values[i] = hold_value
                    
        return values[0]

class MonteCarloEngine(PricingEngine):
    def price(self, S, K, T, r, sigma, option_type='call', num_simulations=10000):
        if T <= 0:
            if option_type == 'call': return np.maximum(S - K, 0)
            else: return np.maximum(K - S, 0)
            
        np.random.seed(42)
        Z = np.random.standard_normal(num_simulations)
        ST = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
        
        if option_type == 'call':
            payoffs = np.maximum(ST - K, 0)
        else:
            payoffs = np.maximum(K - ST, 0)
            
        return np.exp(-r * T) * np.mean(payoffs)
