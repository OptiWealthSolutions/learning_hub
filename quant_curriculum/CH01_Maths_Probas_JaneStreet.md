# Chapitre 01 — Mathématiques Quantitatives, Probabilités d'Entretien & Décision sous Incertitude

> **Rythme estimé** : 4–5 jours · **Niveau** : Pivot EDHEC M1 → Quant Trader / Researcher (Jane Street & Prop Shops)

---

## 1. Calibration : Ce que tu sais déjà vs Ce que tu dois maîtriser

* **Acquis EDHEC M1 (Acquis rapide)** : Espérance, variance, covariance, loi normale, régression OLS, algèbre matricielle de base, capitalisation discrète vs continue.
* **Gap Quant à combler** :
  1. Probabilités conditionnelles avancées, chaînes de Markov absorbantes, temps d'arrêt et martingales ($E[X_{t+1} | \mathcal{F}_t] = X_t$).
  2. Mise à jour bayésienne séquentielle (Beta-Binomial, Normal-Normal conjugués) sous pression temporelle.
  3. Critère de Kelly discret et continu multivarié ($f^* = \Sigma^{-1}\mu$), compromis croissance logarithmique vs drawdown.
  4. Décompositions matricielles critiques pour la finance (Cholesky pour corrélation Monte Carlo, SVD/PCA pour réduction dimensionnelle et pseudo-inverses stables).
  5. Estimation de Fermi (*Estimathon*) et théorie des jeux / market-making asymétrique (*Figgie*).

---

## 2. Théorie & First Principles

### 2.1 Rendements, Ergodicité & Critère de Kelly
* En finance, la richesse suit un processus multiplicatif (non ergodique) : maximiser la moyenne arithmétique mène à la ruine ; il faut maximiser le taux de croissance géométrique attendu $\mathbb{E}[\ln W_T]$.
* Pour un actif continu de dérive $\mu$, taux sans risque $r$ et volatilité $\sigma$ :
  $$f^* = \frac{\mu - r}{\sigma^2}, \qquad g(f) = r + f(\mu - r) - \frac{1}{2}f^2\sigma^2$$
* En multi-actifs : $\mathbf{f}^* = \Sigma^{-1}(\boldsymbol{\mu} - r\mathbf{1})$. En pratique institutionnelle : **Half-Kelly ($0.5 f^*$)** réduit la croissance de 25 % mais divise la variance par 4 et le drawdown typique par 2.

### 2.2 Algèbre Linéaire Appliquée
* **Cholesky ($\Sigma = L L^T$)** : Indispensable pour générer des chocs corrélés $\mathbf{Z}_{\text{corr}} = L \mathbf{Z}$ à partir de normales i.i.d. (Simulation VaR/Options multi-actifs).
* **SVD ($A = U S V^T$) & Valeurs Propres** : Diagnostic du nombre de conditionnement $\kappa(\Sigma) = \lambda_{\max} / \lambda_{\min}$ (détection de colinéarité avant toute inversion de matrice de covariance).

### 2.3 Probabilités d'Entretien (Jane Street / Optiver / Citadel)
* **Symétrie & Linéarité de l'Espérance** : Calculer $\mathbb{E}[\sum X_i]$ sans calculer les probabilités jointes.
* **Récurrence d'États (First-Step Analysis)** : Résoudre les temps d'atteinte (ex: lancer de dé/pièce jusqu'à séquence `HTH`, ruine du joueur).
* **Market Making sur Valeur Inconnue** : Coter un *bid-ask spread* sur une quantité incertaine (ex: somme de cartes, estimation de Fermi) en intégrant la sélection adverse.

---

## 3. Ressources & Liens Directs

* **Hubs & Repos** :
  * [hft.md/jane-street/](https://hft.md/jane-street/) — Sections *Practise & Play* (Monthly Puzzles, Figgie, Estimathon) & *Interview Prep*.
  * [Learn-Quant](https://github.com/MeridianAlgo/Learn-Quant) — Modules `Quantitative Methods - Linear Algebra`, `Bayesian Inference`, `Numerical Methods`, `Kelly Criterion`.
* **Ressources Locales `learning_hub`** :
  * `/Users/leolombardini/Projets/learning_hub/projet_trading_options/06_gestion_risque_position.ipynb` (Section Kelly).
  * `/Users/leolombardini/Projets/learning_hub/Courbe_Apprentissage_Trading_Quant_Dark.pdf` (Ergodicité & Pensée Probabiliste).
* **Papiers & Livres Clés (`Research Platform` + Classiques)** :
  * Kelly, J. L. (1956). *A New Interpretation of Information Rate* (Bell System Technical Journal).
  * **NBER Paper (`research.db`)** : Chernov, M., Kelly, B. T., Malamud, S., & Schwab, J. (2026). *The Hidden Sharpe Ratio* — [NBER w35988](https://www.nber.org/papers/w35988#fromrss).
  * Thorp, E. O. (2006). *The Kelly Criterion in Blackjack, Sports Betting, and the Stock Market*.
  * Zhou, X. — *A Practical Guide to Quantitative Finance Interviews* ("Green Book", Chap. 1–4).

---

## 4. À Coder de Zéro (Pure NumPy / SciPy)

1. **`log_returns_and_compounding(prices)`** : Comparaison vectorisée rendements arithmétiques vs log, vérification de l'effet de drag $-\frac{1}{2}\sigma^2$.
2. **`cholesky_mc_simulator(mu, cov, n_paths, n_steps)`** : Décomposition de Cholesky codée à la main (algorithme de Banachiewicz) + génération de chemins corrélés sans `np.linalg.cholesky` dans la v1, puis benchmark contre NumPy.
3. **`bayesian_winrate_updater(outcomes, alpha0=1, beta0=1)`** : Mise à jour conjuguée Beta-Binomiale + intervalle de crédibilité à 95 % + calcul du Kelly ajusté de l'incertitude des paramètres.
4. **`newton_bisection_root_finder(f, df, x0)`** : Solveurs numériques robustes (Newton-Raphson avec repli bisection).
5. **`markov_absorbing_solver(P)`** : Calcul de la matrice fondamentale $N = (I - Q)^{-1}$ pour trouver les temps moyens d'absorption et probabilités d'absorption de n'importe quelle chaîne de Markov.

---

## 5. Mini-Projet Concret : *Bayesian Kelly Allocator & Figgie Decision Engine*

* **Spécification** :
  1. Simuler 1 000 séquences de paris/trades où la vraie probabilité $p$ et le ratio gain/perte sont inconnus au départ.
  2. Comparer 3 politiques d'allocation : Full Kelly (oracle), Naive Sample Kelly (souvent surestimé → ruine), et **Bayesian Fractional Kelly** (intégrant la distribution postérieure de $\mu$ et $\sigma$).
  3. Implémenter un environnement minimal de jeu **Figgie** (4 joueurs, distribution secrète de couleurs) où ton agent met à jour la probabilité bayésienne de la couleur majoritaire au fil des offres (*quotes*) adverses.
* **Critère de réussite** : Le Bayesian Fractional Kelly surpasse le Naive Sample Kelly en richesse médiane à $T=500$ avec une probabilité de drawdown $>30\%$ divisée par au moins 3.

---

## 6. Idées de Stratégies à Explorer

1. **Uncertainty-Adjusted Kelly Sizing** : Dans tes modèles IA existants, moduler la taille de position proportionnellement à l'inverse de l'incertitude épistémique du modèle (variance prédictive) plutôt qu'un poids fixe.
2. **Bayesian Regime Belief Sizing** : Au lieu d'un switch binaire Bull/Bear, utiliser la probabilité postérieure $P(\text{Régime}_t = \text{HighVol} | \text{Data})$ pour lisser continûment le levier cible.

---

## 7. Drills & Active Recall (Jane Street Mode)

* **Drill 1** : Tu lances un dé équilibré jusqu'à obtenir un 6. Combien de lancers en moyenne, sachant que tous les lancers précédents étaient pairs ? *(Attention au piège du conditionnement !)*.
* **Drill 2** : Quel *bid-ask* cotes-tu sur le nombre total d'avions actuellement en vol au-dessus de l'Europe, avec contrainte d'acheter ou vendre 1 lot si un adversaire clique ? Comment ajustes-tu ton milieu après 3 achats consécutifs sur ton *ask* ?
* **Drill 3** : Résoudre 2 puzzles mensuels sur [jane-street.com/puzzles](https://www.jane-street.com/puzzles/) en formalisant le problème en Python + preuve analytique.
