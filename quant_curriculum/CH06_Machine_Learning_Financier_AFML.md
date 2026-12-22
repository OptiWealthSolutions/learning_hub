# Chapitre 06 — Machine Learning Financier & Feature Engineering sans Fuite (Marcos López de Prado)

> **Rythme estimé** : 6–7 jours · **Niveau** : Quant ML Engineering (*AFML* & *MLAM*)

---

## 1. Calibration : Ce que tu sais déjà vs Ce que tu dois maîtriser

* **Acquis EDHEC M1 / Python** : Scikit-learn classique, `train_test_split`, `RandomForest`, régression logistique, validation croisée K-Fold standard.
* **Gap Quant critique à combler** :
  1. Pourquoi le Machine Learning académique standard échoue systématiquement sur les marchés (non-stationnarité, faible ratio signal/bruit, fuite temporelle dans `KFold`).
  2. **Processus Subordonnés de Clark (1973)** : remplacer les barres temporelles par des **Volume Bars**, **Dollar Bars** et **Tick/Dollar Imbalance Bars (TIB/DIB)**.
  3. **Étiquetage Triple-Barrier Method** (Take-Profit, Stop-Loss ajustés à la volatilité dynamique, Barrière verticale de temps) + **Filtre CUSUM** symétrique.
  4. **Meta-Labeling** : découpler le modèle de direction (Primary Side Model) du modèle ML de **filtrage & sizing probabiliste** (*Bet Sizing* continu).
  5. **Différenciation Fractionnaire à Fenêtre Fixe (FFD)** : trouver le plus petit $d \in (0, 1)$ rendant la série stationnaire (ADF $p < 0.01$) tout en conservant >90 % de corrélation/mémoire avec le niveau de prix.
  6. **Validation Croisée sans Fuite** : **Purged & Embargoed K-Fold** et **CPCV (Combinatorial Purged Cross-Validation)** + **Sequential Bootstrap** (unicité des labels).
  7. Importance des variables non-biaisée (**MDI, MDA, SFI, Clustered Feature Importance ONC**) & **Optimisation d'Hyperparamètres Bayésienne** (Sobol, TPE / Optuna).

---

## 2. Théorie & First Principles

### 2.1 Le Dilemme Stationnarité vs Mémoire : FFD $(1 - B)^d$
* Les rendements log ($d=1$) sont stationnaires mais effacent toute mémoire de long terme (support, tendance, valorisation). Les prix ($d=0$) gardent la mémoire mais ne sont pas stationnaires.
* L'opérateur fractionnaire $(1-B)^d X_t = \sum_{k=0}^\infty \omega_k X_{t-k}$ avec $\omega_0 = 1, \ \omega_k = -\omega_{k-1} \frac{d - k + 1}{k}$ converge rapidement : en tronquant quand $|\omega_k| < \tau$ (FFD), on obtient typiquement $d^* \in [0.25, 0.45]$ — série stationnaire *et* corrélée à $>0.95$ avec la série brute.

### 2.2 Pourquoi le K-Fold standard crée une fuite massive
* En finance, l'étiquette $y_i$ d'une observation $t_i$ dépend de l'intervalle $[t_{i,0}, t_{i,1}]$ (jusqu'à la barrière touchée). Si le jeu d'entraînement chevauche $[t_{j,0}, t_{j,1}]$ du jeu de test, le modèle apprend littéralement le futur du jeu de test.
* **Purging** : retirer du train toute observation dont l'intervalle $[t_{i,0}, t_{i,1}]$ intersecte un intervalle du test.
* **Embargoing** : ajouter une zone tampon de $h\%$ d'observations après chaque bloc de test pour neutraliser l'autocorrélation sérielle résiduelle.

### 2.3 Bet Sizing Probabiliste (Meta-Labeling)
* Un modèle secondaire binaire prédit la probabilité $\hat{p} = P(y = 1 | X)$ que le trade primaire soit gagnant.
* Transformation en taille de position $m \in [0, 1]$ via la fonction de répartition normale centrée réduite :
  $$z = \frac{\hat{p} - 1/K}{\sqrt{\hat{p}(1-\hat{p})}}, \qquad m = \text{side} \times (2\Phi(z) - 1)$$

---

## 3. Ressources & Liens Directs

* **Hubs & Repos** :
  * [C36-CRUNCH-QUANT](https://github.com/CODECRUNCHWORLDWIDE/C36-CRUNCH-QUANT) — Week 09 (*Machine Learning for Trading*).
  * [Learn-Quant](https://github.com/MeridianAlgo/Learn-Quant) — Modules `Machine Learning - Feature Engineering`, `Random Forest`, `Gradient Descent`, `Machine Learning Time Series`.
  * [Quantra-Courses](https://github.com/QuantInsti/Quantra-Courses) — Track *Quantitative Trading ML* (`Random Forest.ipynb`, `Support Vector Machine.ipynb`, `Logistic Regression.ipynb`).
* **Ressources Locales `learning_hub`** :
  * `/Users/leolombardini/Projets/learning_hub/Traite_Quant_ML_Microstructure_Macro_Leo_Lombardini.pdf` (Parties I & II — Chapitres 1 à 6).
  * `/Users/leolombardini/Projets/learning_hub/Traite_Optimisation_Portefeuille_ML_et_Hyperparametres_Leo_Lombardini.pdf` (Tome II — Parties III & IV : CART, RF, GBM, XGBoost, LightGBM, CatBoost, HPO Sobol & GP).
* **Papiers Académiques & `Research Platform`** :
  * López de Prado, M. (2018). *Advances in Financial Machine Learning* (Wiley).
  * López de Prado, M. (2020). *Machine Learning for Asset Managers* (Cambridge).
  * Gu, S., Kelly, B., & Xiu, D. (2020). *Empirical Asset Pricing via Machine Learning* (Review of Financial Studies).
  * **Elsevier/SSRN (`research.db`)** : *Deep Reinforcement Learning and Sentiment-Aware Approaches for Risk-Adjusted Portfolio Optimization* (2027) — [DOI](https://doi.org/10.1007/978-3-032-29003-8_15).
  * **Elsevier/SSRN (`research.db`)** : *GBT-BiLSTM: A novel fusion network with granular-ball computing for financial time series forecasting* (2026) — [DOI](https://doi.org/10.1016/j.eswa.2026.133114).

---

## 4. À Coder de Zéro (Pure NumPy / SciPy + Scikit-Learn API)

1. **`dollar_and_imbalance_bars(ticks_df, threshold)`** : Agrégation de ticks en Dollar Bars et Tick Imbalance Bars (EWMA dynamique de $\mathbb{E}[T]\cdot|2P[b_t=1]-1|$), plus test de normalité (Jarque-Bera) prouvant une meilleure gaussianité que les Time Bars.
2. **`ffd_fracdiff(series, d, thresh=1e-4)`** : Calcul des poids $\omega_k$, transformation FFD et boucle de recherche du $d^*$ minimal passant le test ADF ($p < 0.01$).
3. **`triple_barrier_events_and_labels(close, t_events, pt_sl, target_vol, vertical_horizon)`** : Implémentation complète de l'étiquetage Triple-Barrière + filtre symétrique CUSUM.
4. **`PurgedKFold` & `CPCVSplitter`** : Classe Python héritant de `BaseCrossValidator` (compatible `sklearn`) gérant `t1` (temps de sortie de barrière), `pct_embargo`, et retournant des plis purgés sans aucune fuite.
5. **`mda_sfi_and_bet_sizing(model, X, y, cv)`** : Calcul de l'importance des variables Out-of-Sample par permutation (MDA) et conversion probabiliste vers taille de mise continue.

---

## 5. Mini-Projet Concret : *AFML Meta-Labeling Pipeline (Dollar Bars → FFD → Triple-Barrier → Purged XGBoost)*

* **Spécification** :
  1. Construire un signal primaire simple à fort rappel mais faible précision (ex: croisement EMA, ou cassure Bollinger Mean-Reversion).
  2. Structurer les données en **Dollar Bars**, transformer les variables de prix/volume par **FFD**, et filtrer les entrées par **CUSUM**.
  3. Étiqueter par **Triple-Barrier Method** et entraîner un **LightGBM / Random Forest** en **Meta-Labeling** évalué exclusivement sous **PurgedKFold (5 splits + 1% embargo)**.
  4. Auditer les features avec **MDA (Mean Decrease Accuracy)** — éliminer toute feature à MDA $\le 0$ — puis convertir les probabilités OOS en **Bet Sizing** continu.
* **Critère de réussite** : Le modèle Meta-Labeled améliore le F1-score, réduit le nombre de faux signaux de $>35\%$ et augmente le Sharpe ratio OOS net de frais par rapport au signal primaire seul.

---

## 6. Idées de Stratégies à Explorer

1. **Meta-Labeling sur Stratégies IA Existantes** : Utiliser les logs historiques de tes propres modèles IA pour entraîner un méta-modèle qui apprend à détecter dans quels contextes macro/volatilité tes signaux primaires génèrent des faux positifs (et réduire automatiquement le sizing à 0 dans ces régimes).
2. **Clustered Feature Importance + LightGBM Régime-Conditionné** : Regrouper les features colinéaires (ONC) avant de mesurer leur importance pour éviter le phénomène de dilution des arbres de décision.

---

## 7. Drills & Active Recall

* Pourquoi les arbres de décision (`RandomForest`, `XGBoost`) avec importance **MDI** (In-Sample) sont-ils trompeurs sur des variables bruitées ou hautement corrélées ? Pourquoi préférer **MDA** en `PurgedKFold` ?
* Dans le **Meta-Labeling**, le modèle primaire gère le *Side* (Long/Short), que prédit exactement le modèle secondaire ? Pourquoi cela facilite-t-il drastiquement le réglage du compromis Précision/Rappel ?
* Quel problème statistique résout le **Sequential Bootstrap** par rapport au bootstrap standard sur des labels qui se chevauchent dans le temps ?
