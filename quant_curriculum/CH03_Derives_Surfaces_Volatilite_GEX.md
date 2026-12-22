# Chapitre 03 — Dérivés, Grecs d'Ordre 2, Surfaces de Volatilité & Trading de Convexité

> **Rythme estimé** : 6–7 jours · **Niveau** : Desk Dérivés / Volatilité (Hull + Gatheral + Natenberg)

---

## 1. Calibration : Ce que tu sais déjà vs Ce que tu dois maîtriser

* **Acquis EDHEC M1** : Payoffs Call/Put, parité Call-Put, formule analytique de Black-Scholes, notions de Delta et Gamma.
* **Gap Quant à combler** :
  1. Dérivation rigoureuse de l'EDP de Black-Scholes-Merton par portefeuille auto-financé et lemme d'Itô, mesure risque-neutre $\mathbb{Q}$ (Girsanov), formules Black-76 & Bachelier (taux négatifs).
  2. **Grecs d'ordre 1 & 2 critiques en desk** : Vanna ($\frac{\partial^2 V}{\partial S \partial \sigma}$), Volga/Vomma ($\frac{\partial^2 V}{\partial \sigma^2}$), Charm ($\frac{\partial \Delta}{\partial t}$), et **équation fondamentale du P&L de Gamma Scalping**.
  3. Inversion robuste de volatilité implicite (Newton-Raphson + Brent/Bisection safeguard) et construction de surface sans arbitrage statique (Papillon/Calendrier).
  4. **Volatilité Locale de Dupire (1994)**, paramétrisation **SVI de Gatheral**, **SABR** (taux/FX) et **Heston (1993)** (volatilité stochastique).
  5. Réplication de **Variance Swap** via portefeuille de puts/calls pondérés en $1/K^2$, mécanique VIX et **Gamma Exposure (GEX)** des market makers.
  6. Méthodes numériques avancées : Arbres binomiaux CRR (américaines), Monte Carlo avec variables antithétiques / de contrôle, Longstaff-Schwartz (LSM), Crank-Nicolson (EDP).

---

## 2. Théorie & First Principles

### 2.1 L'Équation Fondamentale du Gamma Scalping
Sous réplication Delta-neutre discrète sur un pas $\Delta t$, le P&L d'une position optionnelle longue vaut au second ordre :
$$\Delta \text{P\&L}_t \approx \frac{1}{2} \Gamma S_t^2 \left[\left(\frac{\Delta S_t}{S_t}\right)^2 - \sigma_{\text{imp}}^2 \Delta t\right] = \frac{1}{2} \Gamma S_t^2 \left(\sigma_{\text{réal}}^2 - \sigma_{\text{imp}}^2\right)\Delta t$$
**Insight crucial** : Acheter une option et la delta-hedger revient à **être long de la volatilité réalisée contre la volatilité implicite** (pondéré par le Dollar Gamma $\Gamma S^2$).

### 2.2 Extraction de Densité & Surface Sans Arbitrage
* **Théorème de Breeden-Litzenberger (1978)** : La densité risque-neutre terminale $q(K)$ est proportionnelle à la dérivée seconde du prix du Call par rapport au strike :
  $$q(K) = e^{rT} \frac{\partial^2 C(K, T)}{\partial K^2}$$
  Condition d'absence d'arbitrage *butterfly* : convexité stricte en $K$ ($q(K) \ge 0$). Condition d'arbitrage *calendar* : la variance totale implicite $w(k, T) = \sigma_{\text{imp}}^2(k, T) \cdot T$ doit être croissante en $T$.
* **Paramétrisation SVI (Stochastic Volatility Inspired — Gatheral)** en log-moneyness $k = \ln(K/F)$ :
  $$w(k) = a + b\left\{\rho(k - m) + \sqrt{(k - m)^2 + \sigma^2}\right\}$$

---

## 3. Ressources & Liens Directs

* **Hubs & Repos** :
  * [Learn-Quant](https://github.com/MeridianAlgo/Learn-Quant) — Modules `Black-Scholes Option Pricing`, `Advanced Options Pricing`, `Finance - Exotic Options`, `Implied Volatility Surface`, `Options Strategies`.
  * [Quantra-Courses](https://github.com/QuantInsti/Quantra-Courses) — Notebooks Options track (`Bull_Call_Spread.ipynb`, `Covered_Call.ipynb`, `Protective_Put.ipynb`).
  * [C36-CRUNCH-QUANT](https://github.com/CODECRUNCHWORLDWIDE/C36-CRUNCH-QUANT) — Week 06 (*Derivatives & Options Pricing*).
  * [hft.md/jane-street/](https://hft.md/jane-street/) — *Options Pricing & Dynamic Hedging*, Hull & Natenberg reading guides.
* **Ressources Locales `learning_hub`** :
  * `/Users/leolombardini/Projets/learning_hub/Traite_Options_Volatilite_et_Produits_Structures_Leo_Lombardini.pdf` (Tome IV — Chapitres 1 à 16).
  * Notebooks locaux `projet_trading_options/` : `02_black_scholes_grecs.ipynb`, `03_delta_hedging_convexite.ipynb`, `04_gamma_exposure_gex.ipynb`, `05_volatilite_implicite_surface.ipynb`, `09_modeles_numeriques_avances.ipynb`.
* **Papiers Académiques & `Research Platform`** :
  * Black, F., & Scholes, M. (1973) & Merton, R. C. (1973).
  * Heston, S. (1993) — *A Closed-Form Solution for Options with Stochastic Volatility*.
  * Breeden, D., & Litzenberger, R. (1978) — *Prices of State-Contingent Claims Implicit in Option Prices*.
  * Dupire, B. (1994) — *Pricing with a Smile*.
  * Gatheral, J. (2006) — *The Volatility Surface: A Practitioner's Guide*.

---

## 4. À Coder de Zéro (Pure NumPy / SciPy)

1. **`bsm_analytical_and_second_order_greeks(S, K, T, r, q, sigma, kind)`** : Prix Call/Put + $\Delta, \Gamma, \nu, \Theta, \rho$ + **Vanna, Volga, Charm**.
2. **`implied_vol_hybrid_solver(market_price, S, K, T, r, kind)`** : Newton-Raphson vectorisé avec repli automatique sur Brent/Bisection dans les ailes (*deep OTM/ITM*) où $\nu \to 0$.
3. **`monte_carlo_variance_reduced(S0, K, T, r, sigma, n_paths)`** : Pricing européen + asiatique/barrière avec **variables antithétiques ($Z$ et $-Z$)** et **control variate** (option européenne analytique) ; mesurer le facteur de réduction de variance.
4. **`svi_surface_calibrator(k_array, iv_array, T)`** : Calibration des 5 paramètres $(a, b, \rho, m, \sigma)$ sous contraintes de Gatheral-Jacquier (absence d'arbitrage papillon) + vérification de densité $q(K) \ge 0$.
5. **`delta_gamma_hedging_simulator(paths, sigma_imp, sigma_real, rebalance_freq)`** : Simulation Monte Carlo de P&L de réplication delta-neutre en vérifiant empiriquement la convergence vers l'intégrale de Dollar Gamma.

---

## 5. Mini-Projet Concret : *Volatility Surface SVI Engine & Gamma Exposure (GEX) Regime Backtester*

* **Spécification** :
  1. Sur données réelles de chaînes d'options (ou via ton architecture `core/engines.py` / `yfinance` dans `projet_trading_options`), extraire la surface IV sur 4 maturités, la lisser par **SVI**, et reconstruire la densité risque-neutre de Breeden-Litzenberger.
  2. Calculer le **GEX Net par strike** et identifier le **Zero-Gamma Flip Level**.
  3. Tester l'hypothèse microstructurelle de flux dealers : en régime `GEX < 0` (dealers short gamma → vendent quand ça baisse, achètent quand ça monte), la volatilité réalisée future à 24h/5j et le kurtosis des rendements sont-ils statistiquement supérieurs au régime `GEX > 0` ?
* **Critère de réussite** : Validation statistique par test de Welch / Kolmogorov-Smirnov et comparaison avec ton notebook existant `07_backtesting_strategie_gex.ipynb`.

---

## 6. Idées de Stratégies à Explorer

1. **Gamma Exposure (GEX) Regime Volatility Switch** : Utiliser le signe du GEX agrégé comme indicateur d'état pour basculer entre stratégie Mean-Reversion (GEX positif, dealers stabilisent le marché) et Breakout/Momentum (GEX négatif, dealers amplifient les mouvements).
2. **Vanna/Charm Expiry Pinning & Flows** : Quantifier les flux mécaniques de re-hedging delta des dealers à l'approche des OPEX mensuelles lorsque l'IV compresse.
3. **Skew Mean-Reversion (25-Delta Risk Reversal)** : Capter la sur-réaction du skew Put OTM (ratio $\sigma_{25\Delta P} / \sigma_{25\Delta C}$) après des mini-corrections lorsque le crédit/macro ne confirme pas le stress.

---

## 7. Drills & Active Recall

* Si un Call 100 vaut 5€ et qu'une action passe de 100 à 102 sans changement de volatilité ni temps, explique l'impact exact du Delta et du Gamma sur le P&L.
* Pourquoi la volatilité implicite d'une option est-elle le **seul paramètre non observable** mais le langage universel de cotation des desks ? Comment un market maker cote-t-il sous régime *Sticky Strike* vs *Sticky Delta* ?
* Sur un Variance Swap, pourquoi la pondération de réplication statique des options OTM est-elle exactement en $1/K^2$ ?
