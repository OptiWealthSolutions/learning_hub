# Chapitre 07 — Backtesting Institutionnel, Audit Statistique & Validation Out-of-Sample

> **Rythme estimé** : 5 jours · **Niveau** : Anti-Overfitting Audit (Bailey, Borwein, López de Prado)

---

## 1. Calibration : Ce que tu sais déjà vs Ce que tu dois maîtriser

* **Acquis EDHEC M1** : Calcul de rendement cumulé, Sharpe ratio simple, comparaison à un benchmark.
* **Gap Quant critique à combler** :
  1. Architecture comparative : **Backtester Vectorisé** (recherche rapide sur milliers d'actifs) vs **Event-Driven** (fidélité d'exécution, carnets, marge, ordres limites).
  2. Taxonomie rigoureuse des **7 biais mortels du backtesting** : Lookahead bias, Survivorship bias, Selection bias / Multiple Testing (*p-hacking*), Latency bias (exécution $t$ vs $t+1$), Ignoring Liquidity/Slippage, Fee underestimation, Stop-loss fill assumptions.
  3. Statistiques d'audit d'overfitting de **Bailey & López de Prado** :
     - **PSR (Probabilistic Sharpe Ratio)** : probabilité que le vrai Sharpe dépasse $SR^*$ en tenant compte de l'asymétrie ($\hat{\gamma}_3$) et de l'aplatissement ($\hat{\gamma}_4$).
     - **DSR (Deflated Sharpe Ratio)** : correction rigoureuse pour le nombre d'essais indépendants $N$ testés pendant la recherche.
     - **MinBTL (Minimum Backtest Length)** : durée minimale d'historique requise avant qu'un Sharpe observé après $N$ essais ne soit juste du bruit.
     - **PBO (Probability of Backtest Overfitting)** via **CSCV** (*Combinatorially Symmetric Cross-Validation*).
  4. Tests non-paramétriques : **Stationary Bootstrap** (Politis-Romano) et permutation Monte Carlo des rendements/signaux.

---

## 2. Théorie & First Principles

### 2.1 Probabilistic Sharpe Ratio (PSR) & Deflated Sharpe Ratio (DSR)
* Le Ratio de Sharpe échantillonné $\widehat{SR}$ est une variable aléatoire dont la variance augmente lorsque les rendements sont asymétriques négativement ($\hat{\gamma}_3 < 0$, typique des stratégies short vol/carry) ou leptokurtiques ($\hat{\gamma}_4 > 3$).
  $$\widehat{PSR}(SR^*) = \Phi\left(\frac{(\widehat{SR} - SR^*)\sqrt{T - 1}}{\sqrt{1 - \hat{\gamma}_3 \widehat{SR} + \frac{\hat{\gamma}_4 - 1}{4}\widehat{SR}^2}}\right)$$
* Si tu as testé $N$ variantes/hyperparamètres pour trouver la meilleure stratégie, le maximum de $N$ variables aléatoires normales croît environ comme $\sqrt{2\ln N}$ ! Le **Deflated Sharpe Ratio (DSR)** fixe le benchmark $SR^*$ égal à cette espérance du maximum sous l'hypothèse nulle ($H_0 : SR = 0$) :
  $$SR^*_0 = \sqrt{V[\{\widehat{SR}_n\}]} \left((1 - \gamma)\Phi^{-1}\left(1 - \frac{1}{N}\right) + \gamma \Phi^{-1}\left(1 - \frac{1}{N e}\right)\right)$$
  où $\gamma \approx 0.5772$ est la constante d'Euler-Mascheroni. Un backtest n'est crédible que si $DSR \ge 0.95$.

### 2.2 Minimum Backtest Length (MinBTL)
* Plus on teste de configurations ($N$ grand), plus il faut d'années d'historique ($T$ grand) pour ne pas sélectionner un artefact statistique :
  $$\text{MinBTL} \approx \frac{2 \ln N}{\mathbb{E}[\widehat{SR}_{\max}]^2}$$
  **Conséquence pratique** : avec seulement 5 ans de données quotidiennes, tester 1 000 combinaisons d'indicateurs garantit mathématiquement un faux positif avec un Sharpe $> 2.0$.

---

## 3. Ressources & Liens Directs

* **Hubs & Repos** :
  * [C36-CRUNCH-QUANT](https://github.com/CODECRUNCHWORLDWIDE/C36-CRUNCH-QUANT) — Week 11 (*Backtesting & Strategy Validation*).
  * [Learn-Quant](https://github.com/MeridianAlgo/Learn-Quant) — Modules `Strategies - Backtesting Engine`, `Performance Analysis`, `Bootstrap`, `Stress Testing`.
* **Ressources Locales `learning_hub`** :
  * `/Users/leolombardini/Projets/learning_hub/Traite_Quant_ML_Microstructure_Macro_Leo_Lombardini.pdf` (Chapitre 5–7 : CPCV & Audit Anti-Overfitting).
  * `/Users/leolombardini/Projets/learning_hub/projet_trading_options/07_backtesting_strategie_gex.ipynb` & `11_backtest_hrp_vs_benchmark.ipynb`.
* **Papiers Académiques & `Research Platform`** :
  * Bailey, D. H., & López de Prado, M. (2014). *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality* (Journal of Portfolio Management).
  * Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2014). *Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on Out-of-Sample Performance* (Notices of the AMS).
  * Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J. (2017). *The Probability of Backtest Overfitting* (Journal of Computational Finance).
  * White, H. (2000). *A Reality Check for Data Snooping* (Econometrica).
  * **NBER Paper (`research.db`)** : *The Hidden Sharpe Ratio* (2026) — [NBER w35988](https://www.nber.org/papers/w35988#fromrss).

---

## 4. À Coder de Zéro (Pure NumPy / SciPy)

1. **`vectorized_backtester_t_plus_1(prices, target_weights, fee_bps, slippage_model)`** : Moteur vectorisé garantissant strictement `weights.shift(1)` (décision à la clôture $t$, exécution à l'ouverture/clôture $t+1$), calcul exact du turnover $\sum |w_{i,t} - w_{i,t-1}^+|$, commissions fixes/bps et slippage quadratique proportionnel au volume/volatilité.
2. **`psr_dsr_and_min_btl(returns, n_trials, var_trials_sr)`** : Implémentation exacte des formules de Bailey & López de Prado (PSR, DSR, MinBTL) avec moments d'ordre 3 et 4 (skewness et kurtosis exacts).
3. **`cscv_probability_of_backtest_overfitting(matrix_M_returns, S=16)`** : Algorithme complet **CSCV** : découpage en $S$ sous-matrices, génération de toutes les combinaisons $\binom{S}{S/2}$ In-Sample / Out-of-Sample, calcul du logit relatif $\lambda_c$ et estimation de la probabilité $P(\lambda_c \le 0) = \text{PBO}$.
4. **`stationary_bootstrap_sharpe_ci(returns, n_boot=2000, avg_block_len=10)`** : Bootstrap stationnaire de Politis & Romano préservant l'autocorrélation des rendements pour construire l'intervalle de confiance réel du Sharpe à 95 %.
5. **`institutional_tear_sheet(returns, benchmark_returns)`** : Génération de toutes les métriques (CAGR, Sharpe, Sortino, Calmar, Omega, Tail Ratio, Gain-to-Pain, MaxDD, Recovery Time, VaR/CVaR 99%).

---

## 5. Mini-Projet Concret : *Horacle Backtest Audit Engine (Zero-Leakage + PBO/DSR Validator)*

* **Spécification** :
  1. Construire une librairie d'audit standalone que tu pourras brancher sur **n'importe laquelle de tes stratégies IA existantes** (`Thanos`, `Horacle`, `Models-Macro`, `Pairs_trading_Lab`).
  2. Soumettre une grille de 100 variantes d'une stratégie simple (ex: Dual-Momentum ou Mean-Reversion) sur un actif et faire passer la matrice des 100 courbes de rendements dans ton calculateur **CSCV / PBO** et **DSR**.
  3. Vérifier l'impact d'un décalage d'exécution $t \to t+1$ et d'un doublement du slippage ($5 \to 10$ bps) sur la survie de l'alpha.
* **Critère de réussite** : Avoir un rapport automatisé produisant un verdict binaire `PASS` / `REJECT` basé sur $DSR \ge 0.95$ et $PBO < 0.25$.

---

## 6. Idées de Stratégies à Explorer

1. **PBO-Gated Strategy Ensemble** : Ne déployer en capital réel que les sous-stratégies dont le DSR roulant sur les 2 dernières années reste positif et dont la dégradation OOS dans CSCV ne dépasse pas 30 %.
2. **Capacity & Slippage Stress Curve** : Tracer le Ratio de Sharpe en fonction de la taille sous gestion (AUM de 10k€ à 10M€) pour identifier le point de rupture dû à l'impact de marché.

---

## 7. Drills & Active Recall

* Quelle est l'erreur mathématique qui rend une stratégie intraday ultra-rentable en backtest (ex: Sharpe = 6) instantanément perdante dès le premier jour en production ? *(Indices : lookahead au tick, midpoint fills sur spread large, absence de latence $t+1$)*.
* Si une stratégie affiche un Sharpe de $2.5$ avec un *skewness* de $-2.2$ et un *kurtosis* de $15$, que devient son **Probabilistic Sharpe Ratio (PSR)** par rapport à une stratégie gaussienne de Sharpe $1.8$ ?
* Pourquoi le **Walk-Forward** classique (une seule fenêtre glissante) reste-t-il fragile face à l'overfitting de chemin historique unique, et comment le **CPCV / CSCV** résout-il ce défaut ?
