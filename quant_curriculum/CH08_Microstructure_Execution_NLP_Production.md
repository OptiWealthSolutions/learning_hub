# Chapitre 08 — Microstructure, Exécution Optimale, NLP/Deep Learning & Architecture Production

> **Rythme estimé** : 7–8 jours · **Niveau** : HFT / Quant Developer / Execution Desk (Jane Street + Almgren-Chriss + Cartea-Jaimungal)

---

## 1. Calibration : Ce que tu sais déjà vs Ce que tu dois maîtriser

* **Acquis EDHEC M1 / Infra actuelle** : Fonctionnement général d'un ordre limite/marché, WebSockets / Python async basique.
* **Gap Quant Engineer à combler** :
  1. **Dynamique du Limit Order Book (LOB L2/L3)** : priorité prix-temps, file d'attente (*queue position*), **Micro-Price** pondéré par le carnet et **Order Flow Imbalance (OFI)** de Cont, Kukanov & Stoikov (2014).
  2. **Mesures empiriques d'illiquidité & toxicité du flux** : Estimateur de spread de Roll (1984), Corwin-Schultz High-Low, Illiquidité d'Amihud, **Lambda de Kyle ($\lambda$)** et **VPIN (Volume-Synchronized Probability of Informed Trading)**.
  3. **Exécution Optimale (Almgren-Chriss 2000)** : arbitrage entre impact de marché (permanent/temporaire) et risque de variance du prix, trajectoires **TWAP, VWAP, POV, Implementation Shortfall**.
  4. **Market Making Mathématique (Avellaneda-Stoikov 2008)** : prix de réserve ajusté à l'inventaire $r(s, q, t) = s - q \gamma \sigma^2 (T - t)$ et spread optimal $\delta^a + \delta^b$.
  5. **Deep Learning Séquentiel & NLP Quantitatif** : Transformers / TCN / LSTM sur carnets d'ordres ou séries macro, **FinBERT** et analyse linguistique *Hawkish/Dovish* (connectée à `Research Platform`).
  6. **Architecture Trading Production & Basse Latence** : Architecture event-driven (`asyncio` / ring buffers sans blocage), protocoles **FIX / ITCH / OUCH / WebSockets**, **Pre-Trade Risk Controls & Kill-Switch** temps réel, latence *tail* (p99/p99.9), arbitrage ETF (AP, iNAV, création/rachat).

---

## 2. Théorie & First Principles

### 2.1 Microstructure : Kyle's Lambda & Order Flow Imbalance (OFI)
* Dans le modèle de **Kyle (1985)**, les teneurs de marché ajustent linéairement le prix face au flux agrégé net $Q_t$ :
  $$\Delta P_t = \lambda Q_t + \epsilon_t$$
  Plus $\lambda$ est élevé, moins le marché est profond (chaque lot exécuté coûte cher en impact).
* **Order Flow Imbalance (OFI)** mesure la pression asymétrique sur le meilleur Bid/Ask entre $t-1$ et $t$ :
  $$OFI_t = \Delta V_t^b \mathbf{1}_{P_t^b \ge P_{t-1}^b} - V_{t-1}^b \mathbf{1}_{P_t^b < P_{t-1}^b} - \Delta V_t^a \mathbf{1}_{P_t^a \le P_{t-1}^a} + V_{t-1}^a \mathbf{1}_{P_t^a > P_{t-1}^a}$$
  OFI explique empiriquement une très grande part des variations de prix à très court terme (de la seconde à la minute).

### 2.2 Exécution Optimale d'Almgren-Chriss (2000)
* Liquider $X$ titres sur $[0, T]$ en minimisant l'espérance du coût d'exécution (*Implementation Shortfall*) plus $\lambda \times \text{Variance}$ du coût :
  $$\min_{\{x_k\}} \ \mathbb{E}[C(x)] + \lambda \mathbb{V}\text{ar}[C(x)]$$
  Donne la trajectoire optimale fermée $x_j = \frac{\sinh(\kappa (T - t_j))}{\sinh(\kappa T)} X$, où $\kappa \propto \sqrt{\lambda \sigma^2 / \eta}$ pilote l'urgence (front-loading quand l'aversion au risque $\lambda$ ou la volatilité $\sigma$ est forte ; TWAP linéaire quand $\lambda \to 0$).

### 2.3 Market Making d'Avellaneda-Stoikov (2008)
* Le market maker ne cote pas autour du Mid-Price $s$, mais autour de son **Indifference / Reservation Price** :
  $$r(s, q, t) = s - q \gamma \sigma^2 (T - t)$$
  S'il est long ($q > 0$), il baisse ses cotations (*ask* plus agressif) pour inciter les acheteurs et réduire son risque d'inventaire.

---

## 3. Ressources & Liens Directs

* **Hubs & Repos** :
  * [hft.md/jane-street/](https://hft.md/jane-street/) — Sections *How Markets Work (LOB, ETF Arbitrage, Market Making)*, *Podcast Signals & Threads*, *Speed, Hardware & Systems Architecture*.
  * [C36-CRUNCH-QUANT](https://github.com/CODECRUNCHWORLDWIDE/C36-CRUNCH-QUANT) — Weeks 08, 10 & 12 (*Algorithmic Execution & Microstructure*, *Deep Learning & Alt Data*, *Production & HFT Architecture*).
  * [Learn-Quant](https://github.com/MeridianAlgo/Learn-Quant) — Modules `Market Microstructure`, `Liquidity Measures`, `Strategies - Market Making`, `Optimal Execution`, `Order Execution Simulator`, `Transaction Cost Analysis (TCA)`, `Sentiment Analysis`.
* **Ressources Locales `learning_hub` & `Research Platform`** :
  * `/Users/leolombardini/Projets/learning_hub/Traite_Quant_ML_Microstructure_Macro_Leo_Lombardini.pdf` (Partie III : Microstructure L2/L3, Micro-Price, OFI, Kyle $\lambda$, VPIN, Almgren-Chriss).
  * `/Users/leolombardini/Projets/Research Platform/` (`backend/nlp.py`, `backend/quant.py`, `backend/scrapers.py`).
* **Papiers Académiques & `Research Platform`** :
  * Kyle, A. S. (1985). *Continuous Auctions and Informed Trading* (Econometrica).
  * Glosten, L. R., & Milgrom, P. R. (1985). *Bid, Ask and Transaction Prices in a Specialist Market with Heterogeneously Informed Traders*.
  * Almgren, R., & Chriss, N. (2000). *Optimal Execution of Portfolio Transactions* (Journal of Risk).
  * Avellaneda, M., & Stoikov, S. (2008). *High-Frequency Trading in a Limit Order Book* (Quantitative Finance).
  * Cont, R., Kukanov, A., & Stoikov, S. (2014). *The Price Impact of Order Book Events* (OFI).
  * Cartea, Á., Jaimungal, S., & Penalva, J. (2015). *Algorithmic and High-Frequency Trading* (Cambridge).
  * **Fed NY Liberty St (`research.db`)** : *Follow the Cash! Microstructure of Repo Markets* (2026) — [NY Fed](https://libertystreeteconomics.newyorkfed.org/2026/09/follow-the-cash-microstructure-of-repo-markets/).
  * **ECB Research (`research.db`)** : *ECB perception of non-banks: a machine learning-based approach* (2026) — [ECB WP 3304](https://www.ecb.europa.eu//pub/pdf/scpwps/ecb.wp3304~9082a5f181.en.pdf).

---

## 4. À Coder de Zéro (Pure NumPy / Async Python)

1. **`limit_order_book_l2_engine()`** : Moteur Python de carnet d'ordres L2 avec priorité prix-temps (`heapq` / `bisect`), traitement des événements (`LIMIT`, `MARKET`, `CANCEL`), calcul en temps réel du **Spread**, du **Micro-Price** et de l'**Order Flow Imbalance (OFI)**.
2. **`liquidity_and_toxicity_suite(trades_df, quotes_df)`** : Implémentation de Roll Spread, Corwin-Schultz High-Low Spread, Amihud Illiquidity, régression de Kyle's $\lambda$, et **VPIN** (Volume Buckets).
3. **`almgren_chriss_trajectory_solver(X, T, sigma, eta, gamma, risk_aversion)`** : Solveur analytique traçant la frontière efficiente coût/variance et générant les tranches optimales vs TWAP/VWAP.
4. **`avellaneda_stoikov_market_maker(mid_paths, gamma, sigma, kappa)`** : Simulation du market maker avec contrôle d'inventaire $q_t$ vs stratégie naïve à spread symétrique (preuve de réduction drastique de la variance du P&L).
5. **`async_oms_with_pretrade_killswitch()`** : Squelette asynchrone `asyncio` d'un OMS/EMS incluant 5 *hard guardrails* obligatoires (Max Order Notional, Max Position Exposure, Price Collar vs Mid, Rate Limiter messages/sec, Emergency Kill-Switch).

---

## 5. Mini-Projet Concret : *L2 Order Book Simulator, Optimal Executor (Almgren-Chriss) & Pre-Trade OMS*

* **Spécification** :
  1. Rejouer un flux synthétique (processus de Poisson d'ordres limites/marché/annulations) ou réel (WebSocket Binance/Coinbase gratuit sur BTC/ETH L2) dans ton simulateur LOB.
  2. Déployer en parallèle deux agents :
     - Un **Optimal Executor** devant acheter/vendre 100 unités via Almgren-Chriss tout en mesurant son **Implementation Shortfall (TCA)** face au prix d'arrivée.
     - Un **Avellaneda-Stoikov Market Maker** cotant en continu tout en maintenant son inventaire borné $|q_t| \le Q_{\max}$.
  3. Intercepter tous les ordres via ton **Pre-Trade Risk Gateway** et injecter des tests chaotiques (*fat-finger* $100\times$, déconnexion feed, inversion de carnet) vérifiant le déclenchement du Kill-Switch en $< 1$ ms.
* **Critère de réussite** : Zéro exception non gérée sous stress test, latence interne mesurée (`p99`), et surperformance nette du market maker ajusté à l'inventaire face au market maker naïf.

---

## 6. Idées de Stratégies à Explorer

1. **OFI + Micro-Price Short-Term Execution Timing** : Ne pas exécuter immédiatement un signal IA ; attendre 5 à 60 secondes que l'OFI local et le Micro-Price confirment ou offrent un *passive fill* au meilleur Bid/Ask pour économiser 1 à 3 bps par trade.
2. **Central Bank NLP Hawkish/Dovish Drift** : Connecter `Research Platform` (discours Fed/BCE/BoE/BoJ en temps réel) à FinBERT / LLM scorer pour générer un signal orthogonal sur les futures taux (SOFR/Euribor) et FX G10.
3. **ETF-Basket Arbitrage Tracking (iNAV)** : Surveiller l'écart entre le prix spot d'un ETF sectoriel et la somme temps réel de ses 10 principaux composants pondérés (mécanique centrale chez Jane Street).

---

## 7. Drills & Active Recall

* Pourquoi la règle empirique d'impact de marché suit-elle une **loi en racine carrée** ($\Delta P \propto \sigma \sqrt{Q / V}$) et non une loi linéaire dans la plupart des marchés liquides ?
* Si tu es Market Maker et que le **VPIN** explose soudainement dans les 5 dernières minutes, que doit faire ton algorithme sur la largeur de ton spread et la taille de tes quotes ? *(Indice : Toxicité / Sélection adverse type Flash Crash).*
* Dans un système HFT Jane Street, pourquoi privilégie-t-on des buffers circulaires pré-alloués (*zero-allocation*) et le *kernel bypass* (OpenOnload/DPDK) plutôt que de réduire simplement la complexité asymptotique en Python ?
