# Chapitre 02 — Séries Temporelles, Cointégration & Économétrie de la Volatilité

> **Rythme estimé** : 6–7 jours · **Niveau** : Econométrie Quant & Arbitrage Statistique

---

## 1. Calibration : Ce que tu sais déjà vs Ce que tu dois maîtriser

* **Acquis EDHEC M1** : Régression linéaire OLS, autocorrélation simple, écart-type historique, notion de bruit blanc.
* **Gap Quant à combler** :
  1. Théorie de la stationnarité (faible vs stricte), théorème de décomposition de Wold, équations de Yule-Walker et algorithme de Durbin-Levinson.
  2. Tests de racine unitaire combinés (ADF + Phillips-Perron + KPSS) pour éviter la régression fallacieuse (*spurious regression*).
  3. Processus continu d'Ornstein-Uhlenbeck (calibration discrète exacte, demi-vie $t_{1/2}$), Cointégration d'Engle-Granger et VECM de Johansen.
  4. **Filtre de Kalman** (modèle espace-état) pour estimer un ratio de couverture dynamique $\beta_t$ en temps réel sans fenêtre arbitraire.
  5. Estimation par **Maximum de Vraisemblance (MLE)** des modèles ARCH(q), GARCH(1,1), asymétrie (GJR-GARCH, EGARCH) et haute fréquence (**HAR-RV**, estimateurs OHLC Yang-Zhang).
  6. Modèles à changement de régime de **Hamilton (HMM)**.

---

## 2. Théorie & First Principles

### 2.1 Stationnarité, Ornstein-Uhlenbeck & Cointégration
* Deux séries non-stationnaires $I(1)$ ($P_{1,t}, P_{2,t}$) sont cointégrées s'il existe $\beta$ tel que $S_t = P_{1,t} - \beta P_{2,t} \sim I(0)$.
* **Modèle d'Ornstein-Uhlenbeck (OU)** :
  $$dS_t = \theta (\mu - S_t)\,dt + \sigma\,dW_t \implies t_{1/2} = \frac{\ln 2}{\theta}$$
  En temps discret $\Delta t$, $S_{t} = c + \phi S_{t-1} + \epsilon_t$ avec $\theta = -\frac{\ln \phi}{\Delta t}$. Si $t_{1/2}$ est trop grand ($> 60$ j) ou négatif ($\phi \ge 1$), aucun edge mean-reverting exploitable.

### 2.2 Filtre de Kalman pour Ratios Dynamiques
* Équation d'état (transition de $\beta_t$ en marche aléatoire) : $\boldsymbol{\beta}_t = \boldsymbol{\beta}_{t-1} + \boldsymbol{\omega}_t$, $\boldsymbol{\omega}_t \sim \mathcal{N}(0, Q)$.
* Équation d'observation : $y_t = x_t^T \boldsymbol{\beta}_t + \nu_t$, $\nu_t \sim \mathcal{N}(0, R)$.
* Permet de mettre à jour la distribution de $\beta_t$ à chaque nouvelle barre sans recalculer d'OLS glissant et avec une erreur de prédiction $e_t$ normalisée prête pour un Z-score propre.

### 2.3 Volatilité Conditionnelle : GARCH(1,1) & HAR-RV
* **GARCH(1,1)** : $\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2$ avec condition de stationnarité $\alpha + \beta < 1$ et variance inconditionnelle $\bar{\sigma}^2 = \frac{\omega}{1 - \alpha - \beta}$.
* **Log-vraisemblance Gaussienne** (à maximiser numériquement) :
  $$\ell(\omega, \alpha, \beta) = -\frac{1}{2}\sum_{t=1}^T \left[\ln(2\pi) + \ln(\sigma_t^2) + \frac{\epsilon_t^2}{\sigma_t^2}\right]$$
* **HAR-RV (Corsi 2009)** : $RV_{t+1}^{(d)} = \beta_0 + \beta_d RV_t^{(d)} + \beta_w RV_t^{(w)} + \beta_m RV_t^{(m)} + \epsilon_{t+1}$ — capture la mémoire longue multi-horizon de la volatilité réalisée bien mieux que GARCH sur données intraday/OHLC.

---

## 3. Ressources & Liens Directs

* **Hubs & Repos** :
  * [C36-CRUNCH-QUANT](https://github.com/CODECRUNCHWORLDWIDE/C36-CRUNCH-QUANT) — Weeks 02 & 03 (*Quantitative Methods & Statistics*, *Time Series Analysis & Cointegration*).
  * [Learn-Quant](https://github.com/MeridianAlgo/Learn-Quant) — Modules `Quantitative Methods - GARCH`, `Cointegration`, `Kalman Filter`, `Regime Detection`, `Volatility Calculator`.
* **Ressources Locales `learning_hub`** :
  * `/Users/leolombardini/Projets/learning_hub/Traite_Series_Temporelles_Volatilite_et_Econometrie_Macro_Leo_Lombardini.pdf` (Tome III — Chapitres 1 à 16).
  * `/Users/leolombardini/Projets/learning_hub/36-CRUNCH-QUANT/Time Series Analysis & Risk Management/TSA.ipynb`.
* **Papiers Académiques & `Research Platform`** :
  * Engle, R. F. (1982) & Bollerslev, T. (1986) — *ARCH & GARCH*.
  * Engle, R. F., & Granger, C. W. J. (1987) — *Co-Integration and Error Correction*.
  * Johansen, S. (1991) — *Estimation and Hypothesis Testing of Cointegration Vectors*.
  * Corsi, F. (2009) — *A Simple Approximate Long-Memory Model of Realized Volatility (HAR-RV)*.
  * **Fed Board FEDS (`research.db`)** : *Capturing Heterogeneity: Machine Learning Approaches to Implied Volatility Forecasting* (2026) — [FEDS Paper](https://www.federalreserve.gov/econres/feds/capturing-heterogeneity-machine-learning-approaches-to-implied-volatility-forecasting.htm).
  * **Elsevier/SSRN (`research.db`)** : *On the Use of Range Volatility Estimators for Rough Fractional Stochastic Volatility Model* (2027) — [DOI](https://doi.org/10.1007/978-3-032-30521-3_21).

---

## 4. À Coder de Zéro (Pure NumPy / SciPy)

1. **`annualized_vol_and_range_estimators(ohlcv)`** : Implémenter l'écart-type classique, EWMA (RiskMetrics $\lambda=0.94$), Parkinson, Garman-Klass et **Yang-Zhang** (gestion des gaps overnight).
2. **`garch11_mle_fitter(returns)`** : Optimisation de la log-vraisemblance par `scipy.optimize.minimize` (L-BFGS-B) avec contraintes $\omega > 0, \alpha \ge 0, \beta \ge 0, \alpha+\beta < 1$ et prévision de la structure à terme $\mathbb{E}_t[\sigma_{t+h}^2]$.
3. **`adf_and_ou_calibrator(spread)`** : Estimation directe des paramètres OU ($\theta, \mu, \sigma_{\text{OU}}$), calcul de la demi-vie $t_{1/2}$ et Hurst Exponent ($R/S$ analysis pour vérifier $H < 0.5$).
4. **`kalman_hedge_ratio(y, x, delta=1e-4)`** : Filtre de Kalman 2D (pente + intercept) retournant la série des $\beta_t$, la variance de prédiction $S_t$ et l'erreur normalisée $e_t / \sqrt{S_t}$.
5. **`har_rv_forecaster(rv_series)`** : Régression HAR-RV walk-forward et comparaison QLIKE / RMSE face au GARCH(1,1).

---

## 5. Mini-Projet Concret : *Adaptive Kalman Stat-Arb & Volatility Regime Switcher*

* **Spécification** :
  1. Scanner un univers d'ETFs sectoriels ou de futures/FX corrélés (ex: `XLE/USO`, `GLD/GDX`, `QQQ/XLK`, `EURUSD/GBPUSD`).
  2. Filtrer les paires par test d'Engle-Granger + Johansen + Exposant de Hurst ($H < 0.45$) + Demi-vie ($5 \le t_{1/2} \le 30$ jours).
  3. Estimer le spread en temps réel via **Kalman Filter** (zéro fuite future) et déclencher des entrées lorsque le Z-score d'innovation $|z_t| > 2.0$, sortie à $0.0$, stop-loss structurel si cassure de cointégration.
  4. Ajouter un filtre **HMM à 2 régimes** (ou GARCH volatility filter) pour couper ou réduire le levier durant les chocs de volatilité extrême.
* **Critère de réussite** : Backtest net de frais (10 bps aller-retour) et slippage montrant un Ratio de Sharpe stable hors-échantillon et une décorrélation au S&P 500 ($\beta_{\text{SPX}} \approx 0$).

---

## 6. Idées de Stratégies à Explorer

1. **HAR-RV vs VIX Volatility Risk Premium (VRP)** : Prédire la volatilité réalisée à 5j/22j avec HAR-RV + Yang-Zhang et comparer au niveau implicite du marché pour capter le VRP quand l'écart dépasse 1.5 écarts-types.
2. **Macro Cointegration Basket (Yield Curve Butterfly)** : Arbitrage 2s5s10s sur taux souverains via vecteurs de cointégration de Johansen (stationnarité du papillon de courbe).

---

## 7. Drills & Active Recall

* Quelle est la différence fondamentale entre **corrélation élevée** et **cointégration** ? Donne un contre-exemple mathématique immédiat.
* Démontrer pourquoi le kurtosis inconditionnel d'un processus ARCH(1) est strictement supérieur à 3 ($K = 3\frac{1-\alpha_1^2}{1-3\alpha_1^2}$ pour $3\alpha_1^2 < 1$).
* Pourquoi un filtre de Kalman évite-t-il le biais de fenêtre (*lookback window sensitivity*) d'un OLS glissant ?
