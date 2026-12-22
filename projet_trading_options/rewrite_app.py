
import streamlit as st
import pandas as pd
import numpy as np
import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram
import scipy.stats as stats

# Import de notre architecture core
from core.data_provider import LSEProvider
from core.portfolio import HierarchicalRiskParity

# Configuration de la page
st.set_page_config(page_title="GEX & HRP Portfolio Manager (Institutional)", layout="wide")

# ---- AUTHENTIFICATION API ----
if 'lse_api_key' not in st.session_state:
    st.session_state['lse_api_key'] = ''
if 'api_validated' not in st.session_state:
    st.session_state['api_validated'] = False

if not st.session_state['api_validated']:
    st.title("🔒 Connexion London Strategic Edge")
    st.markdown("Veuillez entrer votre clé API LSE pour débloquer l'accès aux données de marchés (Options & Historique).")
    
    api_key = st.text_input("Clé API LSE", type="password")
    
    if st.button("Valider"):
        if api_key:
            provider = LSEProvider(api_key=api_key)
            if provider.ping():
                st.session_state['lse_api_key'] = api_key
                st.session_state['api_validated'] = True
                st.success("Connexion réussie ! Chargement de l'interface...")
                st.rerun()
            else:
                st.error("Clé API invalide. Impossible de se connecter à London Strategic Edge.")
        else:
            st.warning("Veuillez entrer une clé.")
    
    st.stop() # Bloque l'exécution du reste du code tant que non validé

# ---- INTERFACE PRINCIPALE ----
st.title("📊 GEX Screener & HRP Portfolio Allocator (Institutional Grade)")
st.markdown("Combinaison de l'analyse Gamma Exposure (Filtrée Smart Money), Régime de Marché (VIX), et Forward-Looking HRP.")

# Initialisation du provider validé
provider = LSEProvider(api_key=st.session_state['lse_api_key'])

# Récupération du VIX
vix_level = provider.get_vix()
vix_regime = "Long Gamma (Calme)" if vix_level < 20 else "Short Gamma (Volatil)"
vix_color = "green" if vix_level < 20 else "red"

st.markdown(f"**Régime de Marché Actuel :** :{vix_color}[{vix_regime} (VIX: {vix_level:.2f})]")

# ---- FONCTIONS OUTILS ----
def get_gamma(row, spot, T, option_type):
    S = spot
    K = row['strike']
    r = 0.04
    sigma = max(row['iv'], 0.01)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    gamma = stats.norm.pdf(d1) / (S * sigma * np.sqrt(T))
    return gamma

@st.cache_data(ttl=3600)
def analyze_asset(_provider, ticker, current_vix):
    spot_price = _provider.get_spot_price(ticker)
    expirations = _provider.get_options_expirations(ticker)
    
    if not expirations or np.isnan(spot_price):
        return None
        
    target_date = expirations[1] if len(expirations) > 1 else expirations[0]
    calls, puts = _provider.get_options_chain(ticker, target_date)
    
    if calls.empty or puts.empty:
        return None
        
    min_strike = min(calls['strike'].min(), puts['strike'].min())
    if spot_price < min_strike * 0.5 or spot_price > min_strike * 2:
        return None
        
    expiration_date = datetime.datetime.strptime(target_date, "%Y-%m-%d")
    today = datetime.datetime.now()
    T = max((expiration_date - today).days / 365.0, 0.001)
    
    calls = calls[calls['oi'] > 0].copy()
    puts = puts[puts['oi'] > 0].copy()
    if calls.empty or puts.empty: return None
    
    # Smart Money Filter: premium > $50,000
    # Premium = price * oi * 100
    calls['premium_traded'] = calls['price'] * calls['oi'] * 100
    puts['premium_traded'] = puts['price'] * puts['oi'] * 100
    
    calls = calls[calls['premium_traded'] >= 50000].copy()
    puts = puts[puts['premium_traded'] >= 50000].copy()
    
    if calls.empty or puts.empty: return None
    
    calls['gamma_val'] = calls.apply(lambda row: get_gamma(row, spot_price, T, 'call'), axis=1)
    puts['gamma_val'] = puts.apply(lambda row: get_gamma(row, spot_price, T, 'put'), axis=1)
    
    calls['GEX'] = calls['gamma_val'] * calls['oi'] * 100 * spot_price
    puts['GEX'] = puts['gamma_val'] * puts['oi'] * 100 * spot_price * -1
    
    df_gex = pd.merge(calls[['strike', 'GEX', 'oi']], puts[['strike', 'GEX', 'oi']], on='strike', how='outer', suffixes=('_call', '_put')).fillna(0)
    df_gex['Total_GEX'] = df_gex['GEX_call'] + df_gex['GEX_put']
    
    call_wall = df_gex.loc[df_gex['Total_GEX'].idxmax()]['strike']
    put_wall = df_gex.loc[df_gex['Total_GEX'].idxmin()]['strike']
    zero_gamma = df_gex.iloc[(df_gex['Total_GEX']).abs().argsort()[:1]]['strike'].values[0]
    
    # Logique de signal ajustée par le régime (VIX)
    if current_vix < 20:
        # Mean Reverting (Aimant)
        if spot_price > zero_gamma:
            position = "LONG"
            tp = call_wall
            sl = zero_gamma if zero_gamma < spot_price else put_wall
        else:
            position = "SHORT"
            tp = put_wall
            sl = zero_gamma if zero_gamma > spot_price else call_wall
    else:
        # Momentum Breakout (Accélérateur)
        if spot_price > zero_gamma:
            position = "LONG"
            tp = spot_price * 1.05 # Momentum target
            sl = zero_gamma
        else:
            position = "SHORT"
            tp = spot_price * 0.95
            sl = zero_gamma
            
    proba = 0.6 if position == "LONG" and spot_price > zero_gamma * 1.02 else 0.45
    if position == "SHORT" and spot_price < zero_gamma * 0.98: proba = 0.6
    
    frais = 0.87
    gain_pot = abs(tp - spot_price) * 10 - frais
    perte_pot = abs(spot_price - sl) * 10 + frais
    rr = gain_pot / max(perte_pot, 0.01)
    
    if proba >= 0.6 and rr >= 1.5: verdict = "ACHAT FORT"
    elif proba >= 0.55 and rr >= 1: verdict = "ACHAT"
    elif proba <= 0.45: verdict = "VENTE"
    else: verdict = "NEUTRE"
    
    # Calcul de l'IV moyenne pondérée par l'OI pour le Forward-Looking HRP
    avg_iv = (calls['iv'] * calls['oi']).sum() / calls['oi'].sum() if calls['oi'].sum() > 0 else 0.2
    
    res = {
        'Ticker': ticker,
        'Spot': round(spot_price, 2),
        'Zero Gamma': round(zero_gamma, 2),
        'Take Profit': round(tp, 2),
        'Stop Loss': round(sl, 2),
        'Verdict': verdict,
        'Avg IV': round(avg_iv, 4)
    }
    
    return res, df_gex

@st.cache_data(ttl=86400)
def run_backtest(_provider, tickers):
    # Ajout de TLT comme actif obligataire refuge
    all_tickers = tickers + ["TLT"]
    returns = _provider.get_historical_returns(all_tickers, period_days=1512) # 6 ans
    if returns.empty:
        raise ValueError("Impossible de récupérer l'historique LSE pour le backtest.")
    
    dates = returns.index
    start_idx = 252
    
    capital_hrp = [100.0]
    capital_ew = [100.0]
    capital_bh = [100.0]
    
    weights_hrp = np.zeros(len(all_tickers))
    weights_ew = np.zeros(len(all_tickers))
    weights_bh = np.zeros(len(all_tickers))
    
    # B&H : equal weight sur les actions, TLT à 0
    idx_actions = [i for i, t in enumerate(all_tickers) if t != "TLT"]
    idx_tlt = all_tickers.index("TLT")
    
    for idx in idx_actions:
        weights_bh[idx] = 1.0 / len(tickers)
        weights_ew[idx] = 1.0 / len(tickers)
    weights_hrp = weights_ew.copy()
    
    port_returns_hrp = []
    port_returns_ew = []
    port_returns_bh = []
    backtest_dates = []
    
    # Proxy VIX pour le rebalancement dynamique (on va utiliser un proxy simple: std sur 20 jours > seuil = crise)
    # Idéalement on utiliserait l'historique VIX via provider.get_historical_returns(["VIX"])
    # Mais par souci de simplicité pour le backtest, on rebalance si la vol(20j) > 2x vol(252j)
    
    last_rebalance_date = dates[start_idx]
    
    for i in range(start_idx, len(dates)):
        date = dates[i]
        ret_today = returns.iloc[i].values
        
        # Dynamic Rebalancing Condition (Vol Spike or 3 months passed)
        recent_vol = returns.iloc[i-20:i].std().mean()
        long_vol = returns.iloc[i-252:i].std().mean()
        
        is_vol_spike = recent_vol > (long_vol * 1.5)
        is_time_rebalance = (date - last_rebalance_date).days > 90
        
        if is_vol_spike or is_time_rebalance:
            last_rebalance_date = date
            lookback_data = returns.iloc[i-252:i][tickers] # HRP on actions only
            
            try:
                hrp = HierarchicalRiskParity(lookback_data)
                weights_hrp_series = hrp.optimize()
                
                weights_hrp = np.zeros(len(all_tickers))
                # En période de vol spike (Short Gamma), on alloue 50% au TLT
                if is_vol_spike:
                    weights_hrp[idx_tlt] = 0.50
                    for t in tickers:
                        idx = all_tickers.index(t)
                        weights_hrp[idx] = weights_hrp_series[t] * 0.50
                else:
                    weights_hrp[idx_tlt] = 0.0
                    for t in tickers:
                        idx = all_tickers.index(t)
                        weights_hrp[idx] = weights_hrp_series[t]
            except:
                pass
            
            # Equal weight baseline suit la même logique de safe haven
            weights_ew = np.zeros(len(all_tickers))
            if is_vol_spike:
                weights_ew[idx_tlt] = 0.50
                for idx in idx_actions: weights_ew[idx] = 0.50 / len(tickers)
            else:
                weights_ew[idx_tlt] = 0.0
                for idx in idx_actions: weights_ew[idx] = 1.0 / len(tickers)
                
        ret_hrp_today = np.dot(weights_hrp, ret_today)
        ret_ew_today = np.dot(weights_ew, ret_today)
        ret_bh_today = np.dot(weights_bh, ret_today)
        
        port_returns_hrp.append(ret_hrp_today)
        port_returns_ew.append(ret_ew_today)
        port_returns_bh.append(ret_bh_today)
        backtest_dates.append(date)
        
        capital_hrp.append(capital_hrp[-1] * (1 + ret_hrp_today))
        capital_ew.append(capital_ew[-1] * (1 + ret_ew_today))
        capital_bh.append(capital_bh[-1] * (1 + ret_bh_today))
        
        weights_hrp = weights_hrp * (1 + ret_today) / (1 + ret_hrp_today)
        weights_ew = weights_ew * (1 + ret_today) / (1 + ret_ew_today)
        weights_bh = weights_bh * (1 + ret_today) / (1 + ret_bh_today)
        
    capital_hrp = capital_hrp[1:]
    capital_ew = capital_ew[1:]
    capital_bh = capital_bh[1:]
    
    def calc_metrics(pr, cap):
        pr = np.array(pr)
        cap = np.array(cap)
        tr = (cap[-1] / cap[0]) - 1
        ar = (1 + tr) ** (252 / len(pr)) - 1
        av = np.std(pr) * np.sqrt(252)
        sharpe = (ar - 0.04) / av if av > 0 else 0
        peak = np.maximum.accumulate(cap)
        drawdown = (cap - peak) / peak
        max_dd = drawdown.min()
        return {
            "Rendement Total": f"{tr*100:.2f}%",
            "Rendement Ann.": f"{ar*100:.2f}%",
            "Ratio de Sharpe": f"{sharpe:.2f}",
            "Max Drawdown": f"{max_dd*100:.2f}%"
        }
        
    metrics = pd.DataFrame({
        "HRP (Dynamique + TLT)": calc_metrics(port_returns_hrp, capital_hrp),
        "1/N (Dynamique + TLT)": calc_metrics(port_returns_ew, capital_ew),
        "Buy & Hold (Actions 100%)": calc_metrics(port_returns_bh, capital_bh)
    }).T
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(backtest_dates, capital_hrp, label="HRP (Dyn + TLT)", linewidth=2, color='blue')
    ax.plot(backtest_dates, capital_ew, label="1/N (Dyn + TLT)", linewidth=2, color='orange')
    ax.plot(backtest_dates, capital_bh, label="Buy & Hold", linewidth=2, color='grey', linestyle='--')
    ax.set_title("Backtest Historique sur 5 ans (Rebalancement Dynamique & Safe Haven)")
    ax.legend()
    
    return metrics, fig

# ---- UI PRINCIPALE ----
if st.sidebar.button("Se Déconnecter"):
    st.session_state['api_validated'] = False
    st.session_state['lse_api_key'] = ''
    st.rerun()

tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]

tab1, tab2, tab3, tab4 = st.tabs(["Screener GEX (Smart Money)", "Profils Graphiques", "Allocation Forward-HRP", "Backtest LSE (Dynamique)"])

with st.spinner("Téléchargement des données depuis London Strategic Edge..."):
    results = []
    gex_data = {}
    
    for t in tickers:
        out = analyze_asset(provider, t, vix_level)
        if out:
            res, df_gex = out
            results.append(res)
            gex_data[t] = (df_gex, res['Spot'], res['Zero Gamma'], res['Take Profit'], res['Stop Loss'])

df_results = pd.DataFrame(results)

with tab1:
    st.subheader("Signaux de Trading GEX (Institutional Filter > $50k)")
    if not df_results.empty:
        st.dataframe(df_results.style.apply(lambda x: ['background: lightgreen' if v == 'ACHAT FORT' else 'background: pink' if v == 'VENTE FORTE' else '' for v in x], subset=['Verdict']))
    else:
        st.warning("Aucune donnée disponible depuis LSE pour le moment.")

with tab2:
    st.subheader("Visualisation des Murs de Gamma Institutionnels")
    for t, data in gex_data.items():
        df_gex, spot, zg, tp, sl = data
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(df_gex['strike'], df_gex['Total_GEX'] / 1e6, width=1.5, color=np.where(df_gex['Total_GEX']>0, 'blue', 'red'), alpha=0.6)
        ax.axvline(spot, color='black', label=f"Spot ({spot})")
        ax.axvline(tp, color='green', label=f"Take Profit")
        ax.axvline(sl, color='red', label=f"Stop Loss")
        ax.axvline(zg, color='orange', linestyle='--', label=f"Zero Gamma")
        ax.set_title(f"Profil GEX Smart Money - {t}")
        ax.legend()
        st.pyplot(fig)

with tab3:
    st.subheader("Optimisation de Portefeuille (Forward-Looking HRP)")
    st.markdown("Le HRP utilise la **Volatilité Implicite (IV)** de LSE pour projeter le risque futur au lieu de se baser uniquement sur le passé.")
    if not df_results.empty:
        buy_tickers = df_results[df_results['Verdict'].isin(['ACHAT FORT', 'ACHAT'])]['Ticker'].tolist()
        if not buy_tickers:
            st.warning("Aucun actif action n'a de signal d'Achat. Allocation 100% en Safe Haven (TLT).")
            st.dataframe(pd.Series([100.0], index=["TLT"]))
        else:
            with st.spinner("Calcul HRP via historique LSE et pondération IV..."):
                returns = provider.get_historical_returns(buy_tickers, 252)
                
                # Extraction du vecteur IV
                iv_vector = df_results.set_index('Ticker')['Avg IV'].loc[buy_tickers]
                
                if len(buy_tickers) == 1 or returns.empty:
                    weights = pd.Series([1.0], index=buy_tickers) if not returns.empty else pd.Series()
                    st.dataframe(weights)
                else:
                    # On passe le vecteur IV pour le Forward-Looking HRP
                    hrp = HierarchicalRiskParity(returns, iv_vector=iv_vector)
                    weights = hrp.optimize()
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.dataframe((weights * 100).round(2))
                    with col2:
                        fig, ax = plt.subplots()
                        ax.pie(weights, labels=weights.index, autopct='%1.1f%%', startangle=90)
                        st.pyplot(fig)

with tab4:
    st.subheader("Backtest Historique (5 ans) via LSE")
    st.markdown("- Rebalancement Dynamique lors de pics de volatilité.
- En cas de crise (Short Gamma), la stratégie alloue 50% sur les obligations souveraines (TLT).")
    with st.spinner("Simulation institutionnelle en cours..."):
        try:
            metrics_df, fig_bt = run_backtest(provider, tickers)
            st.dataframe(metrics_df)
            st.pyplot(fig_bt)
        except Exception as e:
            st.error(f"Erreur Backtest LSE: {e}")
