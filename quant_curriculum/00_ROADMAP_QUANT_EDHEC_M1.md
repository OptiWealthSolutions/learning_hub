# Roadmap Quantitatif Complet — Fast-Track EDHEC M1 → Quant Researcher / Engineer

> **Profil cible** : Étudiant Master 1 Finance (EDHEC) avec maîtrise Python/Pandas en cours, infrastructure locale (`learning_hub`, `Research Platform`, `Horacle OS`) et rythme de croisière ambitieux.
> **Objectif** : Passer d'une solide base académique en finance d'entreprise/marchés à un niveau opérationnel **Quant Researcher / Quant Trader / Quant Developer** capable de concevoir, prouver mathématiquement, coder de zéro, auditer contre l'overfitting et déployer en production des stratégies systématiques.

---

## 1. Philosophie & Stratégie Pédagogique (Science de l'Apprentissage)

L'apprentissage quantitatif échoue souvent pour deux raisons opposées : rester bloqué dans la théorie pure sans coder, ou copier-coller des librairies (`sklearn`, `backtrader`, `pypfopt`) sans comprendre les mathématiques sous-jacentes ni les biais statistiques. Ce cursus applique une boucle stricte en **5 étapes par chapitre** :

1. **Calibration (Pont EDHEC M1 → Quant)** : Ce que tu sais déjà est validé en 15 min ; 90 % de l'énergie va sur le delta institutionnel (stochastique appliqué, matrices aléatoires, microstructure, validation hors-échantillon).
2. **First Principles & Feynman** : Dériver chaque équation clé sur papier ou Markdown avant d'écrire une ligne de code.
3. **Code From Scratch (Pure NumPy / SciPy)** : Implémenter chaque algorithme sans boîte noire avant d'utiliser les frameworks avancés.
4. **Paper Replication & Critique** : Lire 2 à 3 papiers fondateurs ou papiers récents de ta base `Research Platform` (`research.db`) et en reproduire l'idée centrale.
5. **Audit & Drills (Mode Jane Street)** : Tester tes modèles contre l'overfitting (DSR, PBO, CPCV) et entraîner ton intuition probabiliste (puzzles, Fermi/Estimathon, Market Making games).

---

## 2. Inventaire Consolidé des Ressources

### A. Sources Externes (Repos & Hubs Structurants)
* **Jane Street Hub** : [hft.md/jane-street/](https://hft.md/jane-street/) — Culture market-making, *Figgie*, *Estimathon*, puzzles de probabilités, *Signals & Threads*, architecture bas niveau & latence.
* **C36 Crunch Quant** : [github.com/CODECRUNCHWORLDWIDE/C36-CRUNCH-QUANT](https://github.com/CODECRUNCHWORLDWIDE/C36-CRUNCH-QUANT) — Programme institutionnel en 12 semaines, bibliographie académique et labs vectorisés.
* **Learn-Quant (MeridianAlgo)** : [github.com/MeridianAlgo/Learn-Quant](https://github.com/MeridianAlgo/Learn-Quant) — 138 modules Python/JS, 839 tests unitaires, implémentations from scratch (EVT, Copules, Kalman, HRP, Almgren-Chriss).
* **Quantra Courses (QuantInsti)** : [github.com/QuantInsti/Quantra-Courses](https://github.com/QuantInsti/Quantra-Courses) — Notebooks autodidactes options payoffs et ML supervisé appliqué.

### B. Ressources Locales Existantes (`learning_hub`)
* `/Users/leolombardini/Projets/learning_hub/Traite_Optimisation_Portefeuille_ML_et_Hyperparametres_Leo_Lombardini.pdf` (85 p. — Tome II)
* `/Users/leolombardini/Projets/learning_hub/Traite_Series_Temporelles_Volatilite_et_Econometrie_Macro_Leo_Lombardini.pdf` (83 p. — Tome III)
* `/Users/leolombardini/Projets/learning_hub/Traite_Options_Volatilite_et_Produits_Structures_Leo_Lombardini.pdf` (78 p. — Tome IV)
* `/Users/leolombardini/Projets/learning_hub/Traite_Quant_ML_Microstructure_Macro_Leo_Lombardini.pdf` (86 p. — Quant ML & Microstructure)
* `/Users/leolombardini/Projets/learning_hub/projet_trading_options/` (`01_...` à `11_backtest_hrp_vs_benchmark.ipynb`)
* `/Users/leolombardini/Projets/learning_hub/36-CRUNCH-QUANT/Time Series Analysis & Risk Management/TSA.ipynb`
* `/Users/leolombardini/Projets/learning_hub/Courbe_Apprentissage_Trading_Quant_Dark.pdf`

### C. Base Académique Locale (`Research Platform` — 7 439 papiers)
* `/Users/leolombardini/Projets/Research Platform/research.db` — Sources actives : NBER (193), Fed Board FEDS (47), BIS WP (78), ECB Research (84), Elsevier/SSRN (87), Fed NY Liberty St (144).

---

## 3. Architecture du Programme (8 Chapitres — Rythme Rapide)

| Chapitre | Titre | Focus Principal | Mini-Projet Clé |
|---|---|---|---|
| **CH 01** | Maths Quants, Probas & Mental Jane Street | Bayes, Markov, Martingales, Kelly, SVD/Cholesky, Figgie | Bot Kelly Bayésien & Simulateur Figgie / Estimathon |
| **CH 02** | Séries Temporelles, Cointégration & Volatilité | OU Half-Life, Johansen, Kalman Filter, GARCH(1,1) MLE, HAR-RV, HMM | Engine Stat-Arb Kalman + Prévision Vol HAR-RV vs GARCH |
| **CH 03** | Dérivés, Grecs Ordre 2 & Surfaces de Volatilité | BSM PDE, Vanna/Volga/Charm, Gamma Scalping, SVI/SABR, CRR/MC | Calibrateur Surface SVI + Backtest GEX & Gamma Scalping |
| **CH 04** | Portefeuille Institutionnel, RMT & Risque de Queue | KKT/Merton, Black-Litterman, ERC Spinu, Marčenko-Pastur, CVaR, HRP/NCO | Allocateur Multi-Actifs Out-of-Sample (RMT vs ERC vs HRP) |
| **CH 05** | Facteurs, Alpha Cross-Sectional & Macro Quant | Fama-MacBeth, Grinold ($IR = IC\sqrt{BR}$), Nelson-Siegel, Carry | Pipeline Facteur Cross-Sectional Long-Short Neutre au Beta |
| **CH 06** | Machine Learning Financier (Marcos López de Prado) | Dollar Bars, Triple-Barrier, Meta-Labeling, Fracdiff FFD, CPCV, MDA/SFI | Pipeline ML PurgedKFold + XGBoost + Meta-Labeling Sizing |
| **CH 07** | Backtesting Institutionnel & Audit Anti-Overfitting | Lookahead/Survivorship, Slippage $t+1$, PSR, DSR, MinBTL, PBO | Moteur Backtest Vectorisé Cost-Aware & Auditeur Statistique |
| **CH 08** | Microstructure, Exécution, NLP & Production | Carnet L2/L3, OFI, Kyle $\lambda$, VPIN, Almgren-Chriss, Avellaneda-Stoikov, FinBERT, OMS | Simulateur LOB L2 + Exécuteur Almgren-Chriss + OMS Kill-Switch |

---

## 4. Routine Quotidienne Recommandée (Optimisation EDHEC M1 + Quant)
* **Bloc 1 (45 min — Théorie & Papers)** : Lire 1 section d'un Traité PDF + 1 papier associé (`Research Platform` ou classique) avec prise de notes actives.
* **Bloc 2 (90 min — Deep Code From Scratch)** : Implémenter une fonction du chapitre actif dans un notebook/module Python propre avec tests unitaires (`pytest`).
* **Bloc 3 (15 min — Drill / Active Recall)** : 2 puzzles Jane Street / Green Book ou 15 cartes Anki ciblées + check-in de progression dans `Horacle OS`.
