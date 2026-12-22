# Chapitre 05 — Modèles Factoriels, Alpha Cross-Sectional & Macro Quantitative

> **Rythme estimé** : 5–6 jours · **Niveau** : Equity / Macro Quant Research (Grinold-Kahn + Fama-MacBeth)

---

## 1. Calibration : Ce que tu sais déjà vs Ce que tu dois maîtriser

* **Acquis EDHEC M1** : CAPM, Beta, SML, notion intuitive de Fama-French 3 facteurs.
* **Gap Quant à combler** :
  1. **Loi Fondamentale de la Gestion Active (Grinold-Kahn)** : $IR \approx IC \cdot \sqrt{BR} \cdot TC$ — pourquoi l'ampleur des paris indépendants ($BR$) et le coefficient de transfert ($TC$) comptent autant que la qualité du signal ($IC$).
  2. **Régressions de Fama-MacBeth en 2 passes** pour estimer les primes de risque factorielles cross-sectionnelles avec correction d'erreurs-types (Newey-West).
  3. **Modèles Multi-Facteurs Risque/Alpha (Barra)** : orthogonalisation, neutralisation au secteur/beta, contrôle du *factor crowding* et *alpha decay*.
  4. **Économétrie Macroéconomique Multivariée** : VAR(p), SVAR (identification Cholesky / Blanchard-Quah / Sign Restrictions), Projections Locales de Jordà, BVAR Prior de Minnesota, Modèle Dynamique Factoriel (DFM Kalman) et **Courbe des taux** (PCA Niveau/Pente/Courbure & Nelson-Siegel-Svensson).

---

## 2. Théorie & First Principles

### 2.1 Loi Fondamentale de Grinold & Kahn (1999)
$$IR = \frac{\mathbb{E}[R_{\text{actif}}]}{\sigma_{\text{tracking}}} \approx IC \times \sqrt{BR} \times TC$$
* **$IC$ (Information Coefficient)** : Corrélation de rang (Spearman) entre le score prédit $\hat{\alpha}_{i,t}$ et le rendement réalisé $r_{i,t+1}$. Un $IC$ de $0.03$ à $0.05$ régulier est déjà institutionnel.
* **$BR$ (Breadth)** : Nombre de paris *véritablement indépendants* par an. C'est pourquoi un modèle cross-sectional sur 500 actions ou 40 paires macro bat souvent un pari directionnel unique à $IC$ égal.
* **$TC$ (Transfer Coefficient)** : Corrélation entre les poids optimaux théoriques et les poids exécutés après contraintes (long-only, frais, illiquidité).

### 2.2 Neutralisation & Décomposition d'Alpha
* Pour isoler l'alpha pur $u_{i,t}$ d'un signal brut $S_{i,t}$, on le projette orthogonalement aux expositions de risque connues $B$ (Beta, Taille, Secteurs, Volatilité) :
  $$S_{\text{neutre}} = \left(I - B(B^T B)^{-1} B^T\right) S$$
* Sans cette étape, un "signal ML" ou Momentum ne fait souvent que charger implicitement sur le facteur Beta ou Small-Cap.

### 2.3 Courbe des Taux & Facteurs Macro
* **PCA sur la courbe des taux** (maturités 3M à 30Y) : >98 % de la variance est expliquée par **3 facteurs orthogonaux** : *Level* (PC1), *Slope* (PC2), *Curvature* (PC3).
* **Modèle paramétrique de Nelson-Siegel** :
  $$y(\tau) = \beta_0 + \beta_1 \left(\frac{1 - e^{-\tau/\lambda}}{\tau/\lambda}\right) + \beta_2 \left(\frac{1 - e^{-\tau/\lambda}}{\tau/\lambda} - e^{-\tau/\lambda}\right)$$

---

## 3. Ressources & Liens Directs

* **Hubs & Repos** :
  * [C36-CRUNCH-QUANT](https://github.com/CODECRUNCHWORLDWIDE/C36-CRUNCH-QUANT) — Week 05 (*Factor Models & Alpha Generation*).
  * [Learn-Quant](https://github.com/MeridianAlgo/Learn-Quant) — Modules `Factor Models`, `Statistical Arbitrage`, `Momentum Trading`, `Yield Curve`, `CAPM & Beta`.
* **Ressources Locales `learning_hub`** :
  * `/Users/leolombardini/Projets/learning_hub/Traite_Series_Temporelles_Volatilite_et_Econometrie_Macro_Leo_Lombardini.pdf` (Tome III — Partie III : VAR, SVAR, BVAR, Johansen VECM, DFM Kalman, MIDAS).
  * `/Users/leolombardini/Projets/learning_hub/Traite_Quant_ML_Microstructure_Macro_Leo_Lombardini.pdf` (Partie IV : Courbe des taux, Merton Crédit & Données Point-in-Time).
* **Papiers Académiques & `Research Platform`** :
  * Fama, E. F., & French, K. R. (1993, 2015) — *3-Factor & 5-Factor Asset Pricing Models*.
  * Harvey, C. R., Liu, Y., & Zhu, H. (2016) — *...and the Cross-Section of Expected Returns* (seuil $t$-stat $> 3.0$ face au data mining).
  * **BIS Bulletin (`research.db`)** : *Monetary policy transmission to exchange rates: the role of currency carry trades* (2026) — [BIS Bull 124](https://www.bis.org/publ/bisbull124.htm).
  * **NBER Paper (`research.db`)** : *The Last Arbitrage? Capital Flows, Development, and Infrastructure as an Asset Class* (2026) — [NBER w36022](https://www.nber.org/papers/w36022#fromrss).
  * **ECB Research (`research.db`)** : *Let the tree decide: FABART. A non-parametric factor model for nonlinear oil shock transmission* (2026) — [ECB WP 3265](https://www.ecb.europa.eu//pub/pdf/scpwps/ecb.wp3265~cde079e4dc.en.pdf).

---

## 4. À Coder de Zéro (Pure NumPy / SciPy)

1. **`fama_macbeth_two_pass(returns_panel, factors_panel)`** : Étape 1 (régressions temporelles pour obtenir $\hat{\beta}_i$), Étape 2 (régressions cross-sectionnelles à chaque date $t$ pour extraire les primes $\hat{\lambda}_t$) + statistiques $t$ corrigées de Newey-West (HAC).
2. **`cross_sectional_ic_and_decay(signal_df, forward_returns_dict)`** : Calcul du Rank-IC (Spearman) quotidien/mensuel, $t$-stat d'IC, IR, analyse par quantiles (D1 vs D10) et courbe de décroissance (*Alpha Decay*) à horizons $1, 5, 10, 21$ jours.
3. **`orthogonal_factor_neutralizer(alpha_vec, exposure_matrix)`** : Neutralisation exacte par projection orthogonale aux expositions sectorielles et Beta marché, plus normalisation Z-score *winsorisée* (clip $\pm 3\sigma$).
4. **`nelson_siegel_and_pca_yield_curve(yields_df)`** : Extraction des 3 composantes Level/Slope/Curvature par SVD/PCA et calibration non-linéaire de Nelson-Siegel.

---

## 5. Mini-Projet Concret : *Sector- & Beta-Neutral Cross-Sectional Factor Engine*

* **Spécification** :
  1. Sur un univers de 50 à 100 actions liquides (ou ETFs globaux/indices), construire 3 signaux orthogonaux : **Residual Momentum** (rendement résiduel après neutralisation Fama-French 3F, Blitz et al.), **Low-Beta / Quality**, et **Short-Term Reversal**.
  2. Neutraliser chaque signal au Beta et au secteur, combiner par poids d'Information Ratio glissants (sans fuite future).
  3. Construire le portefeuille Dollar-Neutral Long Top 20% / Short Bottom 20% avec rebalancement contrôlé par contrainte de turnover.
  4. Mesurer l'IC moyen, le Ratio d'Information net de frais, la corrélation au marché ($\approx 0$) et les *drawdowns* historiques (notamment les *Momentum Crashes* type 2009).
* **Critère de réussite** : $t$-stat de Fama-MacBeth $> 2.5$ et preuve documentée que le *Residual Momentum* divise le drawdown des crashs de momentum par rapport au momentum brut.

---

## 6. Idées de Stratégies à Explorer

1. **Residual Momentum (Blitz, Huij & Martens 2011)** : Éliminer l'exposition dynamique au Beta marché du momentum classique pour supprimer les crashs violents lors des retournements de marché.
2. **FX Carry Conditionné au Stress de Liquidité** : Exploiter les différentiels de taux G10, mais couper/inverser automatiquement l'exposition lorsque la volatilité implicite FX ou les spreads crédit dépassent un seuil critique (référencé BIS Bull 124).
3. **Yield Curve Slope & Macro Surprise Nowcasting** : Trader les paires de futures obligataires (2Y vs 10Y) à partir des résidus de la courbe Nelson-Siegel + surprises d'inflation/emploi Point-in-Time.

---

## 7. Drills & Active Recall

* Selon Harvey, Liu & Zhu (2016), pourquoi un $t$-statistique de $2.0$ ($p < 0.05$) ne suffit-il plus pour valider un nouveau facteur alpha ? Quel seuil minimal recommandent-ils ?
* Explique pourquoi le **Residual Momentum** résiste aux *Momentum Crashes* alors que le Momentum standard s'effondre en mars 2009 ou novembre 2020.
* Pourquoi les données fondamentales macro et bilan doivent-elles impérativement être stockées en **Point-in-Time (bitemporal)** et non en *Restated*?
