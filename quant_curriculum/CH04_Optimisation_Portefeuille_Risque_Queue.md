# Chapitre 04 — Construction de Portefeuille Institutionnelle, Matrices Aléatoires & Risque de Queue

> **Rythme estimé** : 6 jours · **Niveau** : Asset Management Quant & Gestion des Risques Extrêmes

---

## 1. Calibration : Ce que tu sais déjà vs Ce que tu dois maîtriser

* **Acquis EDHEC M1 (Tronc commun PC)** : Frontière efficiente de Markowitz, GMV, Portefeuille Tangent (MSR), notions de Shrinkage (Ledoit-Wolf).
* **Gap Quant à combler** :
  1. Algèbre analytique de Merton (constantes $A, B, C, \Delta$), conditions **KKT** sous contraintes réalistes (short-ban, turnover penalty) et Critical Line Algorithm (CLA).
  2. **Modèle Bayésien de Black-Litterman** ($\Pi = \delta \Sigma w_{\text{eq}}$, matrice de vues $P, Q, \Omega$).
  3. **Equal Risk Contribution (ERC / Risk Parity)** par décomposition d'Euler et résolution convexe exacte de **Spinu (2013)**.
  4. **Théorie des Matrices Aléatoires (RMT — Loi de Marčenko-Pastur)** : distinguer le bruit empirique du signal réel dans $\hat{\Sigma}$, algorithme de *Denoising* et *Detoning* (López de Prado, *MLAM*).
  5. Optimisation en risque asymétrique : **Moyenne-CVaR** (linéarisation de Rockafellar-Uryasev) et **CDaR** (Conditional Drawdown-at-Risk).
  6. Allocation Hiérarchique par Machine Learning : **HRP**, **HERC (Raffinot)** et **NCO (Nested Clustered Optimization)**.
  7. Théorie des Valeurs Extrêmes (**EVT — Peaks-Over-Threshold & GPD**) et **Copules de Student-t** pour la dépendance de queue.

---

## 2. Théorie & First Principles

### 2.1 Pourquoi Markowitz échoue Out-of-Sample (Effet "Error Maximization")
* Markowitz nécessite d'inverser $\hat{\Sigma}$. Pour $N$ actifs et $T$ observations ($q = N/T$), les plus petites valeurs propres de $\hat{\Sigma}$ sont fortement sous-estimées par le bruit d'échantillonnage et explosent dans $\hat{\Sigma}^{-1}$.
* **Loi de Marčenko-Pastur** : Pour une matrice de bruit pur, les valeurs propres de la matrice de corrélation restent bornées dans $[\lambda_-, \lambda_+]$ où :
  $$\lambda_{\pm} = \sigma^2 \left(1 \pm \sqrt{\frac{N}{T}}\right)^2$$
  Tout $\lambda_i \le \lambda_+$ relève du bruit pur et doit être rétréci vers sa moyenne (*Constant Residual Eigenvalue Method*) avant optimisation.

### 2.2 Risk Parity (ERC) & Théorème d'Euler
* La volatilité $\sigma_p(\mathbf{w}) = \sqrt{\mathbf{w}^T \Sigma \mathbf{w}}$ étant positivement homogène de degré 1, par le théorème d'Euler :
  $$\sigma_p(\mathbf{w}) = \sum_{i=1}^N w_i \frac{\partial \sigma_p}{\partial w_i} = \sum_{i=1}^N \underbrace{\frac{w_i (\Sigma \mathbf{w})_i}{\sqrt{\mathbf{w}^T \Sigma \mathbf{w}}}}_{RC_i}$$
* **Equal Risk Contribution** impose $RC_i = \frac{\sigma_p}{N} \ \forall i$. Formulation convexe de Spinu (2013) : $\min_{\mathbf{x} > 0} \frac{1}{2}\mathbf{x}^T \Sigma \mathbf{x} - \frac{1}{N} \sum \ln x_i$, puis normalisation $\mathbf{w}^* = \mathbf{x}^* / \sum x_i^*$.

### 2.3 HRP & NCO (López de Prado)
* **HRP** évite totalement l'inversion matricielle $\Sigma^{-1}$ : (1) Clustering hiérarchique sur distance de corrélation $d_{ij} = \sqrt{\frac{1}{2}(1-\rho_{ij})}$, (2) Quasi-diagonalisation de la matrice, (3) Bisection récursive par variance inverse.
* **NCO** résout le meilleur des deux mondes : applique Markowitz *intra-cluster* (là où la corrélation interne est haute et stable) puis *inter-cluster* (sur des clusters décorrélés bien conditionnés).

---

## 3. Ressources & Liens Directs

* **Hubs & Repos** :
  * [C36-CRUNCH-QUANT](https://github.com/CODECRUNCHWORLDWIDE/C36-CRUNCH-QUANT) — Weeks 04 & 07 (*Portfolio Theory & Asset Allocation*, *Risk Management*).
  * [Learn-Quant](https://github.com/MeridianAlgo/Learn-Quant) — Modules `Portfolio Optimizer`, `Black Litterman`, `Risk Parity`, `Hierarchical Risk Parity (HRP)`, `Copulas`, `Extreme Value Theory`, `Expected Shortfall`.
* **Ressources Locales `learning_hub`** :
  * `/Users/leolombardini/Projets/learning_hub/Traite_Optimisation_Portefeuille_ML_et_Hyperparametres_Leo_Lombardini.pdf` (Tome II — Chapitres 1 à 8).
  * `/Users/leolombardini/Projets/learning_hub/projet_trading_options/11_backtest_hrp_vs_benchmark.ipynb`.
* **Papiers Académiques & `Research Platform`** :
  * Ledoit, O., & Wolf, M. (2004). *Honey, I Shrunk the Sample Covariance Matrix*.
  * Black, F., & Litterman, R. (1992). *Global Portfolio Optimization*.
  * Spinu, F. (2013). *An Algorithm for Computing Risk Parity Weights*.
  * López de Prado, M. (2016). *Building Diversified Portfolios that Outperform Out-of-Sample* (HRP) & *MLAM* Ch. 2 & 7 (RMT Denoising, NCO).
  * Rockafellar, R. T., & Uryasev, S. (2000). *Optimization of Conditional Value-at-Risk*.
  * **BIS WP (`research.db`)** : *Embracing carbon uncertainty in portfolio construction* (2026) — [BIS Work 1362](https://www.bis.org/publ/work1362.htm).
  * **ECB WP (`research.db`)** : *Identifying relationship-level effects using covariance restrictions* (2026) — [ECB WP 3238](https://www.ecb.europa.eu//pub/pdf/scpwps/ecb.wp3238~5b04fbe5e5.en.pdf).

---

## 4. À Coder de Zéro (Pure NumPy / SciPy)

1. **`max_drawdown_O_N_and_cdar(equity_curve, alpha=0.95)`** : Calcul du Drawdown courant, Max Drawdown et durée sous l'eau en complexité stricte $O(N)$ (via `np.maximum.accumulate`), plus Conditional Drawdown-at-Risk.
2. **`var_cvar_evt_suite(returns, alpha=0.99)`** : Comparaison Paramétrique (Gaussien + Cornish-Fisher ajusté skew/kurtosis), Historique, Monte Carlo et **EVT Peaks-Over-Threshold (GPD)**. Validation via tests **Kupiec POF** et **Christoffersen**.
3. **`marchenko_pastur_denoiser(cov_matrix, T, N)`** : Implémentation exacte du seuillage de Marčenko-Pastur + *Detoning* (suppression de la composante de marché $\lambda_1$ avant clustering).
4. **`erc_spinu_optimizer(cov_matrix, risk_budgets=None)`** : Implémentation de l'optimiseur convexe exact de Spinu et vérification que $RC_i = b_i \sigma_p$ à $10^{-8}$ près.
5. **`hrp_and_nco_allocator(returns_df)`** : Coder HRP complet (distance, single linkage, quasi-diagonalisation, bisection récursive) + implémentation de NCO avec clustering optimal (ONC).

---

## 5. Mini-Projet Concret : *Out-of-Sample Institutional Allocation Benchmark (MVO vs RMT-Denoised vs ERC vs HRP vs NCO)*

* **Spécification** :
  1. Sur un univers de 25 à 40 actifs multi-classes (Actions sectorielles US/EU, Obligations 2Y/10Y/20Y, Or, Matières Premières, Devises G10) sur 15 ans.
  2. Exécuter un backtest **Walk-Forward mensuel** avec pénalité de turnover et frais de transaction réalistes (5–10 bps).
  3. Auditer 6 modèles : `1/N`, `MVO Sample`, `MVO Ledoit-Wolf`, `MVO Marčenko-Pastur Denoised`, `Risk Parity ERC`, `HRP`, et `NCO`.
  4. Comparer les performances *Out-of-Sample* en régime normal vs crises (2008, Mars 2020, Choc Taux 2022) : Sharpe, Sortino, CVaR 99%, MaxDD, Herfindahl Concentration Index, Turnover annuel.
* **Critère de réussite** : Démontrer empiriquement la réduction d'instabilité des poids (turnover) et la supériorité de CVaR/Sharpe OOS des méthodes robustes (RMT, ERC, HRP/NCO) face au MVO naïf.

---

## 6. Idées de Stratégies à Explorer

1. **Detoned HRP + Volatility Targeting** : Utiliser une matrice de corrélation *detoned* (sans facteur marché global) pour construire les clusters HRP, puis appliquer un *Volatility Target* annuel fixe (ex: 10 %).
2. **Cornish-Fisher Risk-Parity Dynamic Deleverage** : Ajuster l'allocation ERC non pas sur la variance simple, mais sur la CVaR modifiée de Cornish-Fisher pour anticiper les régimes à fort kurtosis/skew négatif.

---

## 7. Drills & Active Recall

* Pourquoi la **VaR** n'est-elle pas une mesure de risque cohérente selon Artzner et al. (1999) ? Construire un contre-exemple à 2 obligations qui viole la sous-additivité.
* Que signifie le *Detoning* d'une matrice de corrélation et pourquoi est-il dangereux de l'omettre avant d'appliquer un clustering hiérarchique en actions ?
* Démontrer comment l'optimiseur convexe de Spinu transforme la contrainte non-linéaire $w_i (\Sigma w)_i = w_j (\Sigma w)_j$ en un problème strictement convexe unique.
