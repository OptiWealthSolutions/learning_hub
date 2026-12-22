import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import pdist, squareform
from scipy.optimize import minimize

class HierarchicalRiskParity:
    """
    Implémentation de l'algorithme Hierarchical Risk Parity (HRP) de Marcos López de Prado.
    """
    def __init__(self, returns_df: pd.DataFrame, iv_vector: pd.Series = None):
        self.returns = returns_df
        self.corr = returns_df.corr()
        
        if iv_vector is not None and not iv_vector.empty:
            # Assure l'alignement des index
            iv = iv_vector.reindex(self.corr.index).fillna(self.returns.std() * np.sqrt(252))
            # HRP Forward-looking : Cov = diag(IV) x Corr x diag(IV)
            iv_diag = np.diag(iv.values)
            self.cov = pd.DataFrame(
                np.dot(np.dot(iv_diag, self.corr.values), iv_diag),
                index=self.corr.index,
                columns=self.corr.columns
            )
        else:
            self.cov = returns_df.cov()
        
    def get_distance_matrix(self):
        # Distance basée sur la corrélation: d = sqrt(0.5 * (1 - corr))
        # Clip pour éviter les petites valeurs négatives dues aux imprécisions flottantes
        dist = np.sqrt(np.clip((1.0 - self.corr) / 2.0, 0, 1))
        return dist

    def get_quasi_diag(self, link):
        # Trie les items de manière à ce que les clusters similaires soient adjacents
        link = link.astype(int)
        sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
        num_items = link[-1, 3] # Nombre total d'éléments initiaux
        while sort_ix.max() >= num_items:
            sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
            df0 = sort_ix[sort_ix >= num_items]
            i = df0.index
            j = df0.values - num_items
            sort_ix[i] = link[j, 0]
            df0 = pd.Series(link[j, 1], index=i + 1)
            sort_ix = pd.concat([sort_ix, df0])
            sort_ix = sort_ix.sort_index()
            sort_ix.index = range(sort_ix.shape[0])
        return sort_ix.tolist()

    def get_cluster_var(self, cov, c_items):
        # Calcule la variance d'un cluster
        cov_ = cov.iloc[c_items, c_items]
        ivp = 1.0 / np.diag(cov_)
        ivp /= ivp.sum()
        w_ = ivp.reshape(-1, 1)
        c_var = np.dot(np.dot(w_.T, cov_), w_)[0, 0]
        return c_var

    def get_rec_bipart(self, cov, sort_ix):
        # Bisection récursive
        w = pd.Series(1.0, index=sort_ix)
        c_items = [sort_ix]
        while len(c_items) > 0:
            c_items = [i[j:k] for i in c_items for j, k in ((0, len(i) // 2), (len(i) // 2, len(i))) if len(i) > 1]
            for i in range(0, len(c_items), 2):
                c_items0 = c_items[i]
                c_items1 = c_items[i + 1]
                c_var0 = self.get_cluster_var(cov, c_items0)
                c_var1 = self.get_cluster_var(cov, c_items1)
                alpha = 1 - c_var0 / (c_var0 + c_var1)
                w[c_items0] *= alpha
                w[c_items1] *= 1 - alpha
        return w

    def optimize(self):
        # 1. Distance matrix
        dist = self.get_distance_matrix()
        
        # 2. Clustering hiérarchique
        # On utilise une distance condensée pour scipy
        condensed_dist = squareform(dist, checks=False)
        link = linkage(condensed_dist, method='single')
        self.linkage_matrix = link
        
        # 3. Quasi-diagonalisation
        sort_ix = self.get_quasi_diag(link)
        
        # 4. Bisection récursive
        weights = self.get_rec_bipart(self.cov, sort_ix)
        weights.index = self.returns.columns[weights.index]
        return weights.sort_values(ascending=False)

def inverse_volatility_allocation(returns_df: pd.DataFrame, iv_vector: pd.Series = None):
    if iv_vector is not None and not iv_vector.empty:
        vols = iv_vector.reindex(returns_df.columns).fillna(returns_df.std() * np.sqrt(252))
    else:
        vols = returns_df.std() * np.sqrt(252)
        
    inv_vol = 1.0 / vols
    weights = inv_vol / inv_vol.sum()
    return weights.sort_values(ascending=False)


def minimum_variance_allocation(returns_df: pd.DataFrame, iv_vector: pd.Series = None):
    corr = returns_df.corr()
    if iv_vector is not None and not iv_vector.empty:
        iv = iv_vector.reindex(corr.index).fillna(returns_df.std() * np.sqrt(252))
        iv_diag = np.diag(iv.values)
        cov = pd.DataFrame(np.dot(np.dot(iv_diag, corr.values), iv_diag), index=corr.index, columns=corr.columns)
    else:
        cov = returns_df.cov() * 252
        
    num_assets = len(cov)
    args = (cov.values,)
    
    def min_var_objective(weights, cov_matrix):
        return np.dot(weights.T, np.dot(cov_matrix, weights))
        
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0})
    bounds = tuple((0.0, 1.0) for asset in range(num_assets))
    initial_weights = np.array(num_assets * [1. / num_assets])
    
    result = minimize(min_var_objective, initial_weights, args=args, method='SLSQP', bounds=bounds, constraints=constraints)
    
    weights = pd.Series(result.x, index=cov.columns)
    return weights.sort_values(ascending=False)


def allocate_by_regime(returns_df: pd.DataFrame, vix_level: float, iv_vector: pd.Series = None) -> tuple[pd.Series, str]:
    if vix_level < 20:
        engine_name = "Inverse Volatility (Régime Calme)"
        weights = inverse_volatility_allocation(returns_df, iv_vector)
    elif vix_level < 25:
        engine_name = "Hierarchical Risk Parity (Transition)"
        hrp = HierarchicalRiskParity(returns_df, iv_vector)
        weights = hrp.optimize()
    else:
        engine_name = "Minimum Variance (Régime Toxique / Krach)"
        weights = minimum_variance_allocation(returns_df, iv_vector)
        
    return weights, engine_name
