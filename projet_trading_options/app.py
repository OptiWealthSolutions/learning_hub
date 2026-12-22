import streamlit as st
import pandas as pd
import numpy as np
import datetime
import math
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from scipy.cluster.hierarchy import dendrogram
import scipy.stats as stats
import importlib
import core.data_provider
import core.portfolio
importlib.reload(core.data_provider)
importlib.reload(core.portfolio)

# Import de notre architecture core
import math
from scipy import stats
from core.data_provider import LSEProvider
from core.portfolio import HierarchicalRiskParity, allocate_by_regime
from core.db import init_db, save_gex_metrics, get_gex_history

# Initialisation de la base de données historique
init_db()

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

def black_scholes_price(S, K, T, r, sigma, option_type):
    if T <= 0 or sigma <= 0:
        return np.maximum(0.0, S - K) if option_type == 'call' else np.maximum(0.0, K - S)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == 'call':
        return S * stats.norm.cdf(d1) - K * np.exp(-r * T) * stats.norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * stats.norm.cdf(-d2) - S * stats.norm.cdf(-d1)

@st.cache_data(ttl=3600)
def analyze_asset(_provider, ticker, current_vix):
    spot_price = _provider.get_spot_price(ticker)
    expirations = _provider.get_options_expirations(ticker)
    
    if not expirations or np.isnan(spot_price):
        return None
        
    target_date = expirations[1] if len(expirations) > 1 else expirations[0]
    # Multi-Expiration GEX Aggregation (Total Aggregate GEX Profile)
    if hasattr(_provider, 'get_options_expirations'):
        expirations = _provider.get_options_expirations(ticker)
    elif hasattr(_provider, 'get_expiration_dates'):
        expirations = _provider.get_expiration_dates(ticker)
    else:
        expirations = []
    today = datetime.datetime.now()
    valid_expirations = []
    
    if expirations:
        for exp in expirations:
            try:
                exp_d = datetime.datetime.strptime(exp, "%Y-%m-%d")
                days = (exp_d - today).days
                if 0 <= days <= 45:
                    valid_expirations.append((exp, max(days / 365.0, 0.001)))
            except:
                continue
                
    if not valid_expirations:
        try:
            exp_d = datetime.datetime.strptime(target_date, "%Y-%m-%d")
            valid_expirations = [(target_date, max((exp_d - today).days / 365.0, 0.001))]
        except:
            valid_expirations = [(target_date, 30.0 / 365.0)]
            
    all_calls = []
    all_puts = []
    
    for exp_str, T in valid_expirations[:3]: # Agrégation des 3 plus proches expirations
        calls_exp, puts_exp = _provider.get_options_chain(ticker, exp_str)
        if calls_exp.empty or puts_exp.empty: continue
        
        calls_exp = calls_exp[calls_exp['oi'] > 0].copy()
        puts_exp = puts_exp[puts_exp['oi'] > 0].copy()
        if calls_exp.empty or puts_exp.empty: continue
        
        calls_exp['premium_traded'] = calls_exp['price'] * calls_exp['oi'] * 100
        puts_exp['premium_traded'] = puts_exp['price'] * puts_exp['oi'] * 100
        
        c_smart = calls_exp[calls_exp['premium_traded'] >= 50000]
        p_smart = puts_exp[puts_exp['premium_traded'] >= 50000]
        if not c_smart.empty and not p_smart.empty:
            calls_exp = c_smart.copy()
            puts_exp = p_smart.copy()
            
        calls_exp['gamma_val'] = calls_exp.apply(lambda r: get_gamma(r, spot_price, T, 'call'), axis=1)
        puts_exp['gamma_val'] = puts_exp.apply(lambda r: get_gamma(r, spot_price, T, 'put'), axis=1)
        
        calls_exp['GEX'] = calls_exp['gamma_val'] * calls_exp['oi'] * 100 * spot_price
        puts_exp['GEX'] = puts_exp['gamma_val'] * puts_exp['oi'] * 100 * spot_price * -1
        
        all_calls.append(calls_exp[['strike', 'GEX', 'oi', 'iv']])
        all_puts.append(puts_exp[['strike', 'GEX', 'oi', 'iv']])
        
    if not all_calls or not all_puts:
        return None
        
    calls = pd.concat(all_calls).groupby('strike', as_index=False).agg({'GEX': 'sum', 'oi': 'sum', 'iv': 'mean'})
    puts = pd.concat(all_puts).groupby('strike', as_index=False).agg({'GEX': 'sum', 'oi': 'sum', 'iv': 'mean'})
    
    df_gex = pd.merge(calls[['strike', 'GEX', 'oi']], puts[['strike', 'GEX', 'oi']], on='strike', how='outer', suffixes=('_call', '_put')).fillna(0)
    df_gex['Total_GEX'] = df_gex['GEX_call'] + df_gex['GEX_put']
    
    call_wall = df_gex.loc[df_gex['GEX_call'].idxmax()]['strike']
    put_wall = df_gex.loc[df_gex['GEX_put'].abs().idxmax()]['strike']
    
    # Zero Gamma (Flip Level): Trouver le vrai croisement Net GEX proche du spot sur les strikes actifs
    df_active = df_gex[(df_gex['oi_call'] > 0) | (df_gex['oi_put'] > 0)].sort_values('strike').reset_index(drop=True)
    if df_active.empty: df_active = df_gex.sort_values('strike').reset_index(drop=True)
    
    # Filtrer autour du spot (+/- 25%)
    df_near = df_active[(df_active['strike'] >= spot_price * 0.75) & (df_active['strike'] <= spot_price * 1.25)]
    if df_near.empty: df_near = df_active
    
    total_gex = df_near['Total_GEX'].values
    strikes = df_near['strike'].values
    sign_flips = np.where(np.diff(np.sign(total_gex)))[0]
    
    if len(sign_flips) > 0:
        flip_strikes = strikes[sign_flips]
        zero_gamma = flip_strikes[np.abs(flip_strikes - spot_price).argmin()]
    else:
        zero_gamma = df_near.iloc[(df_near['Total_GEX']).abs().argsort()[:1]]['strike'].values[0]
        
    # Logique de signal ajustée par le régime (VIX)
    if current_vix < 20:
        # Mean Reverting (Aimant)
        if spot_price > zero_gamma:
            position = "LONG"
            tp = call_wall if call_wall > spot_price else spot_price * 1.05
            sl_candidate = zero_gamma if zero_gamma < spot_price else spot_price * 0.95
            max_risk = min(spot_price * 0.05, abs(tp - spot_price) * 2)
            sl = max(sl_candidate, spot_price - max_risk)
        else:
            position = "SHORT"
            tp = put_wall if put_wall < spot_price else spot_price * 0.95
            sl_candidate = zero_gamma if zero_gamma > spot_price else spot_price * 1.05
            max_risk = min(spot_price * 0.05, abs(spot_price - tp) * 2)
            sl = min(sl_candidate, spot_price + max_risk)
    else:
        # Momentum Breakout (Accélérateur)
        if spot_price > zero_gamma:
            position = "LONG"
            tp = spot_price * 1.05 # Momentum target
            sl = max(zero_gamma, spot_price * 0.95)
        else:
            position = "SHORT"
            tp = spot_price * 0.95
            sl = min(zero_gamma, spot_price * 1.05)
            
    proba = 0.6 if position == "LONG" and spot_price > zero_gamma * 1.02 else 0.45
    if position == "SHORT" and spot_price < zero_gamma * 0.98: proba = 0.6
    
    # Calcul du Risk:Reward ratio (basé sur la distance des prix purs)
    dist_tp = abs(tp - spot_price)
    dist_sl = abs(spot_price - sl)
    rr = dist_tp / max(dist_sl, 0.01)
    if dist_tp < 0.10: rr = 0.0
    
    if position == "LONG":
        if proba >= 0.6 and rr >= 1.5: verdict = "ACHAT FORT"
        elif proba >= 0.55 and rr >= 1.0: verdict = "ACHAT"
        else: verdict = "NEUTRE"
    else:
        if proba >= 0.6 and rr >= 1.5: verdict = "VENTE FORTE"
        elif proba >= 0.55 and rr >= 1.0: verdict = "VENTE"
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
        'Avg IV': round(avg_iv, 4),
        'Risk/Reward': round(rr, 2)
    }
    
    # Archiver les niveaux dans SQLite pour l'historique GEX
    save_gex_metrics(ticker, round(spot_price, 2), round(zero_gamma, 2), round(tp, 2), round(sl, 2))
    
    return res, df_gex

def generate_live_portfolio(_provider, df_results, current_vix):
    if df_results.empty: return pd.DataFrame(), 0, 0, pd.DataFrame()
    
    tickers = df_results['Ticker'].tolist()
    returns = _provider.get_historical_returns(tickers, 252)
    if returns.empty: return pd.DataFrame(), 0, 0, pd.DataFrame()
    
    # On aligne l'IV avec les colonnes récupérées
    actual_tickers = list(returns.columns)
    iv_vector = df_results.set_index('Ticker')['Avg IV'].loc[actual_tickers]
    
    try:
        base_weights, engine_name = allocate_by_regime(returns, current_vix, iv_vector=iv_vector)
    except Exception as e:
        base_weights = pd.Series(1.0 / len(actual_tickers), index=actual_tickers)
        engine_name = "Default (Error fallback)"
        
    portfolio = []
    net_exp = 0
    gross_exp = 0
    
    for _, row in df_results.iterrows():
        t = row['Ticker']
        spot = row['Spot']
        zg = row['Zero Gamma']
        
        if t not in base_weights.index: 
            continue
            
        bw = base_weights[t]
        
        # Le verdict vient de l'analyse GEX
        verdict = row.get('Verdict', 'NEUTRE')
        direction = 1 if 'ACHAT' in verdict else (-1 if 'VENTE' in verdict else 0)
        
        # Filtre MACRO (Coupe-circuit VIX)
        if current_vix > 25 and direction == 1:
            direction = 0 # On force le passage en CASH pour les LONG si panique
            weight = 0.0
            ordre = "CASH (Macro Block)"
            strategie = "Aucune (Attente)"
            tp = spot
            sl = spot
            true_rr = 0.0
        else:
            weight = bw * direction
            if direction != 0:
                ordre = 'LONG (Achat)' if direction == 1 else 'SHORT (Vente)'
                
                # Prix d'entrée réel = Prix actuel du marché (Exécution Immédiate)
                spot = round(row['Spot'], 2)
                
                # Preserver les vrais niveaux GEX de analyze_asset
                orig_tp = row.get('Take Profit', spot * (1.05 if direction==1 else 0.95))
                orig_sl = row.get('Stop Loss', spot * (0.95 if direction==1 else 1.05))
                tp = orig_tp
                sl = orig_sl
                
                # Invalidation de sécurité simple
                if direction == 1:
                    if tp <= spot: tp = spot * 1.05
                    if sl >= spot: sl = spot * 0.95
                else:
                    if tp >= spot: tp = spot * 0.95
                    if sl <= spot: sl = spot * 1.05
                
                strategie = "CFD / Action (GEX Levels)"
                
                # Dynamic Qty estimation for Net Risk/Reward filter
                cap_alloc = abs(weight) * capital
                est_qty = max(round(cap_alloc / spot, 2), 0.01)
                
                # Transaction fees: $1 in, $1 out = $2.00 total per position
                fee_total = 2.00
                
                gain_brut = abs(tp - spot) * est_qty
                perte_brute = abs(spot - sl) * est_qty
                
                gain_net = max(gain_brut - fee_total, 0.0)
                perte_nette = perte_brute + fee_total
                
                true_rr_net = gain_net / max(perte_nette, 0.01)
                
                # Strict Quality Filter: R/R Net doit être >= 1.5
                if true_rr_net < 1.5:
                    ordre = 'CASH (RR Net < 1.5)'
                    weight = 0.0
                    true_rr = 0.0
                else:
                    true_rr = true_rr_net
                    
                iv = row.get('Avg IV', 0.2)
                t_years = 21.0 / 365.0
            else:
                ordre = 'CASH (Neutre)'
                strategie = "Aucune"
                tp = spot
                sl = spot
                true_rr = 0.0
                iv = 0.2
                t_years = 21.0 / 365.0
        
        net_exp += weight
        gross_exp += abs(weight)
        
        # Probabilités (simplifiées pour CFD)
        def calc_prob(S, target, vol, time_y, is_up):
            if S == 0 or target == 0 or vol == 0: return 0.0
            d = (math.log(target / S)) / (vol * math.sqrt(time_y))
            if is_up:
                return 1 - stats.norm.cdf(d)
            else:
                return stats.norm.cdf(d)
                
        is_tp_up = tp > spot
        is_sl_up = sl > spot
        prob_tp = calc_prob(spot, tp, iv, t_years, is_tp_up) if direction != 0 else 0.0
        prob_sl = calc_prob(spot, sl, iv, t_years, is_sl_up) if direction != 0 else 0.0
        
        portfolio.append({
            'Actif': t,
            'Ordre': ordre,
            'Stratégie': strategie,
            'Allocation': weight,
            'Spot': spot,
            'Flip (Zero Gamma)': zg,
            'Take Profit': tp,
            'Stop Loss': sl,
            'Risk/Reward': round(true_rr, 2) if direction != 0 else 0.0,
            'Prob. Touch TP': f"{prob_tp*100:.1f}%" if direction != 0 else "N/A",
            'Prob. Touch SL': f"{prob_sl*100:.1f}%" if direction != 0 else "N/A",
            '_raw_weight': weight
        })
        
    df_port = pd.DataFrame(portfolio)
    return df_port, net_exp, gross_exp, returns

# ---- UI PRINCIPALE ----
if st.sidebar.button("Se Déconnecter"):
    st.session_state['api_validated'] = False
    st.session_state['lse_api_key'] = ''
    st.rerun()

tickers = ["SPY", "QQQ", "AAPL", "MSFT", "AMZN", "TSLA", "JNJ", "UNH", "JPM", "V", "XOM", "CVX"]

tab1, tab2, tab3, tab4 = st.tabs(["Screener GEX (Smart Money)", "Profils Graphiques", "Asset Allocation (Regime-Based)", "GEX Portfolio Engine (Live)"])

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
                    # On passe le vecteur IV pour l'allocation dynamique
                    weights, engine_name = allocate_by_regime(returns, vix_level, iv_vector=iv_vector)
                    
                    st.success(f"Moteur Actif : **{engine_name}** (VIX: {vix_level:.2f})")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.dataframe((weights * 100).round(2))
                    with col2:
                        fig, ax = plt.subplots()
                        ax.pie(weights, labels=weights.index, autopct='%1.1f%%', startangle=90)
                        st.pyplot(fig)

with tab4:
    st.subheader("Moteur de Portefeuille Long/Short GEX (Temps Réel)")
    
    capital = st.number_input("Capital initial à allouer ($)", min_value=100.0, max_value=1000000.0, value=2500.0, step=100.0)
    
    st.markdown("Ce moteur génère les signaux institutionnels **pour aujourd'hui** en comparant le Spot Price au Mur de Zero Gamma.")
    st.markdown("- 🟢 **LONG** : Spot > Zero Gamma (Marché calme et soutenu)\n- 🔴 **CASH** : Spot < Zero Gamma (Marché instable, position coupée)\n- Sizing : Moteur Dynamique (Régime VIX)")
    
    with st.spinner("Calcul des pondérations Long/Short en cours..."):
        try:
            df_port, net_exp, gross_exp, returns_hist = generate_live_portfolio(provider, df_results, vix_level)
            
            if not df_port.empty:
                col1, col2, col3 = st.columns(3)
                col1.metric("Exposition Brute (Gross)", f"{gross_exp*100:.2f}%")
                col2.metric("Exposition Nette (Net)", f"{net_exp*100:.2f}%")
                col3.metric("Capital Brut Utilisé", f"${capital * gross_exp:,.2f}")
                
                # Renommer la colonne Spot pour l'interface
                df_port = df_port.rename(columns={'Spot': 'Prix d\'Entrée (Spot)'})
                
                # Ajout des colonnes Monétaires Nettes de Frais ($1 entrée + $1 sortie = $2.00 total)
                df_port['Capital Alloué ($)'] = (df_port['Allocation'].abs() * capital).round(2)
                df_port['Qty'] = (df_port['Capital Alloué ($)'] / df_port['Prix d\'Entrée (Spot)']).round(2)
                df_port['Capital Déployé ($)'] = (df_port['Qty'] * df_port['Prix d\'Entrée (Spot)']).round(2)
                
                # Frais fixes de $2.00 par position active
                df_port['Frais ($)'] = df_port['Ordre'].apply(lambda x: "$2.00" if "CASH" not in str(x) else "$0.00")
                
                # Calculs Nets de Frais
                def calc_tp_net(row):
                    if "CASH" in str(row['Ordre']) or row['Qty'] == 0: return "$0.00"
                    gain_brut = abs(row['Take Profit'] - row['Prix d\'Entrée (Spot)']) * row['Qty']
                    gain_net = max(gain_brut - 2.00, 0.0)
                    return f"+${gain_net:,.2f}"
                    
                def calc_sl_net(row):
                    if "CASH" in str(row['Ordre']) or row['Qty'] == 0: return "$0.00"
                    perte_brute = abs(row['Prix d\'Entrée (Spot)'] - row['Stop Loss']) * row['Qty']
                    perte_nette = perte_brute + 2.00
                    return f"-${perte_nette:,.2f}"
                    
                df_port['Take Profit Net ($)'] = df_port.apply(calc_tp_net, axis=1)
                df_port['Stop Loss Net ($)'] = df_port.apply(calc_sl_net, axis=1)
                
                # Formatage
                df_port['Capital Alloué ($)'] = df_port['Capital Alloué ($)'].apply(lambda x: f"${x:,.2f}")
                df_port['Capital Déployé ($)'] = df_port['Capital Déployé ($)'].apply(lambda x: f"${x:,.2f}")
                df_port['Allocation'] = (df_port['Allocation'] * 100).round(2).astype(str) + "%"
                
                # Suppression des anciennes colonnes brutes si présentes
                cols_to_drop = ['_raw_weight', 'Take Profit ($)', 'Stop Loss ($)']
                existing_drops = [c for c in cols_to_drop if c in df_port.columns]
                
                # Mise en forme du dataframe
                def style_orders(val):
                    if 'LONG' in str(val): return 'color: green; font-weight: bold'
                    if 'SHORT' in str(val): return 'color: red; font-weight: bold'
                    return ''
                
                styled_df = df_port.drop(columns=existing_drops).style.map(style_orders, subset=['Ordre'])
                st.dataframe(styled_df, use_container_width=True)
                
                # Graphique des poids
                fig, ax = plt.subplots(figsize=(8, 4))
                colors = ['green' if w > 0 else 'red' for w in df_port['_raw_weight']]
                ax.bar(df_port['Actif'], df_port['_raw_weight'] * 100, color=colors)
                ax.axhline(0, color='black', linewidth=1)
                ax.set_ylabel("Allocation (%)")
                ax.set_title("Répartition du Portefeuille Long/Short")
                st.pyplot(fig)
                
                st.markdown("---")
                st.subheader("Graphiques Intraday / Niveaux GEX (Style TradingView)")
                
                for _, row in df_port.iterrows():
                    ticker = row['Actif']
                    spot = row['Prix d\'Entrée (Spot)']
                    tp = row['Take Profit']
                    sl = row['Stop Loss']
                    zg = row['Flip (Zero Gamma)']
                    direction = row['Ordre']
                    
                    df_ohlc = provider.get_historical_ohlc(ticker, period_days=90)
                    if not df_ohlc.empty:
                        fig_tv = go.Figure(data=[go.Candlestick(x=df_ohlc.index,
                                        open=df_ohlc['open'],
                                        high=df_ohlc['high'],
                                        low=df_ohlc['low'],
                                        close=df_ohlc['close'],
                                        name=ticker)])
                        
                        # Ligne de prix actuel (Spot)
                        fig_tv.add_hline(y=spot, line_dash="solid", line_color="black", annotation_text=f"Spot: {spot}", annotation_position="bottom right")
                        
                        # Historique GEX
                        df_gex_hist = get_gex_history(ticker)
                        if not df_gex_hist.empty:
                            # Plotting historical levels
                            fig_tv.add_trace(go.Scatter(x=df_gex_hist.index, y=df_gex_hist['zero_gamma'], mode='lines', name='Zero Gamma (Hist)', line=dict(color='orange', dash='dot')))
                            fig_tv.add_trace(go.Scatter(x=df_gex_hist.index, y=df_gex_hist['take_profit'], mode='lines', name='Take Profit (Hist)', line=dict(color='green', dash='dot')))
                        fig_tv = go.Figure(data=[go.Candlestick(x=df_ohlc.index, open=df_ohlc['open'], high=df_ohlc['high'], low=df_ohlc['low'], close=df_ohlc['close'], name='Prix')])
                        fig_tv.add_trace(go.Scatter(x=[df_ohlc.index[0], df_ohlc.index[-1]], y=[zg, zg], mode='lines', line=dict(color='purple', width=2, dash='dash'), name='Zero Gamma'))
                        
                        # Ajout des lignes Entry, TP, SL
                        fig_tv.add_trace(go.Scatter(x=[df_ohlc.index[0], df_ohlc.index[-1]], y=[spot, spot], mode='lines', line=dict(color='blue', width=2, dash='dot'), name='Prix d\'Entrée'))
                        fig_tv.add_trace(go.Scatter(x=[df_ohlc.index[0], df_ohlc.index[-1]], y=[tp, tp], mode='lines', line=dict(color='green', width=2), name='Take Profit (Max Profit)'))
                        fig_tv.add_trace(go.Scatter(x=[df_ohlc.index[0], df_ohlc.index[-1]], y=[sl, sl], mode='lines', line=dict(color='red', width=2), name='Stop Loss (Max Loss)'))
                        
                        title_str = f"{ticker} - Intraday & Profil GEX ({direction})"
                        fig_tv.update_layout(title=title_str,
                                             xaxis_title="Date",
                                             yaxis_title="Prix ($)",
                                             template="plotly_white",
                                             height=600,
                                             xaxis_rangeslider_visible=False)
                        st.plotly_chart(fig_tv, use_container_width=True)
                    else:
                        st.warning(f"Impossible de charger l'historique OHLC pour {ticker}.")
                
                # --- MONTE CARLO SIMULATION ---
                if not returns_hist.empty and gross_exp > 0:
                    st.markdown("---")
                    st.subheader("Simulation Monte Carlo (Détention OPEX : 21 Jours)")
                    st.markdown("Projection du capital simulée via un Mouvement Brownien Géométrique corrélé (calibré sur l'IV actuelle).")
                    
                    days = 21
                    simulations = 1000
                    
                    # 1. Matrice de corrélation
                    corr_matrix = returns_hist.corr().fillna(0).values
                    corr_matrix += np.eye(len(corr_matrix)) * 1e-6 # Force Positive Semi-Definite
                    try:
                        L = np.linalg.cholesky(corr_matrix)
                    except:
                        L = np.eye(len(corr_matrix))
                    
                    # 2. Volatilité quotidienne implicite
                    iv_dict = df_results.set_index('Ticker')['Avg IV'].to_dict()
                    daily_vols = np.array([iv_dict.get(t, 0.2) / np.sqrt(252) for t in returns_hist.columns])
                    
                    # 3. Poids du portefeuille
                    weights_dict = {row['Actif']: row['_raw_weight'] for _, row in df_port.iterrows()}
                    w_array = np.array([weights_dict.get(t, 0.0) for t in returns_hist.columns])
                    
                    # 4. Simulation CFD (Linear) avec Early Exit
                    Z = np.random.normal(size=(days, simulations, len(returns_hist.columns)))
                    Z_corr = np.einsum('ijk,lk->ijl', Z, L) # shape: (days, sim, assets)
                    daily_returns_sim = Z_corr * daily_vols
                    stock_paths_returns = np.exp(np.cumsum(daily_returns_sim, axis=0)) # (days, sim, assets)
                    
                    port_equity_paths = np.zeros((days, simulations))
                    total_cash = capital
                    
                    # Pour chaque actif du portefeuille
                    for idx, ticker in enumerate(returns_hist.columns):
                        row = df_port[df_port['Actif'] == ticker]
                        if row.empty: continue
                        row = row.iloc[0]
                        
                        qty = row.get('Qty', 0)
                        direction_str = row['Ordre']
                        if qty <= 0 or 'CASH' in direction_str: continue
                        
                        direction = 1 if 'LONG' in direction_str else -1
                        spot = row['Prix d\'Entrée (Spot)']
                        tp = row['Take Profit']
                        sl = row['Stop Loss']
                        
                        # Déduction immédiate des frais d'entrée ($1.00)
                        alloc = (qty * spot) + 1.00
                        total_cash -= alloc
                        
                        S_paths = spot * stock_paths_returns[:, :, idx] # (days, sim)
                        final_prices = S_paths.copy()
                        fees_exit = np.full(simulations, 1.00) # $1.00 frais de sortie
                        
                        # Trailing Stop & Early Exit (Path-dependent)
                        for sim_idx in range(simulations):
                            path = S_paths[:, sim_idx]
                            current_sl = sl
                            
                            for d_idx, p_val in enumerate(path):
                                # Trailing Stop : si le prix parcourt 50% de la distance vers le TP, on remonte le SL au Breakeven (spot)
                                if direction == 1:
                                    if p_val >= spot + 0.5 * (tp - spot):
                                        current_sl = max(current_sl, spot)
                                    if p_val >= tp or p_val <= current_sl:
                                        final_prices[d_idx:, sim_idx] = p_val
                                        break
                                else:
                                    if p_val <= spot - 0.5 * (spot - tp):
                                        current_sl = min(current_sl, spot)
                                    if p_val <= tp or p_val >= current_sl:
                                        final_prices[d_idx:, sim_idx] = p_val
                                        break
                                
                        pnl_paths = (qty * (final_prices - spot) * direction) - fees_exit
                        port_equity_paths += ((qty * spot) + pnl_paths)
                        
                    port_equity_paths += total_cash
                    equity_paths = np.vstack([np.full((1, simulations), capital), port_equity_paths])
                    
                    fig_mc = go.Figure()
                    for i in range(min(100, simulations)): 
                        fig_mc.add_trace(go.Scatter(x=np.arange(days+1), y=equity_paths[:, i], mode='lines', line=dict(color='blue', width=1), opacity=0.05, showlegend=False))
                        
                    p10 = np.percentile(equity_paths, 10, axis=1)
                    p50 = np.percentile(equity_paths, 50, axis=1)
                    p90 = np.percentile(equity_paths, 90, axis=1)
                    
                    fig_mc.add_trace(go.Scatter(x=np.arange(days+1), y=p90, mode='lines', line=dict(color='green', width=3), name='P90 (Optimiste)'))
                    fig_mc.add_trace(go.Scatter(x=np.arange(days+1), y=p50, mode='lines', line=dict(color='orange', width=3), name='P50 (Médiane)'))
                    fig_mc.add_trace(go.Scatter(x=np.arange(days+1), y=p10, mode='lines', line=dict(color='red', width=3), name='P10 (Pessimiste)'))
                    
                    fig_mc.update_layout(title=f"CFD (Early Exit) : Capital Engagé (${capital:,.2f}) sur 21 jours", xaxis_title="Jours", yaxis_title="Capital ($)", template="plotly_white", height=600)
                    st.plotly_chart(fig_mc, use_container_width=True)
                    
                    # --- NOUVEAUX KPIs ---
                    st.markdown("### Indicateurs de Risque (Monte Carlo CFD)")
                    start_cap = capital
                    p5 = np.percentile(equity_paths, 5, axis=1)
                    var_95 = start_cap - p5[-1]
                    
                    peaks = np.maximum.accumulate(equity_paths, axis=0)
                    drawdowns = (peaks - equity_paths) / peaks
                    max_dd = np.mean(np.max(drawdowns, axis=0))
                    
                    expected_payoff = np.mean(equity_paths[-1, :]) - start_cap
                    win_rate = np.mean(equity_paths[-1, :] > start_cap) * 100
                    
                    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
                    kpi1.metric("Value at Risk (VaR 95%) 21j", f"-${var_95:,.2f}")
                    kpi2.metric("Max Drawdown Estimé", f"-{max_dd*100:.2f}%")
                    kpi3.metric("Espérance de Gain (21j)", f"${expected_payoff:,.2f}", f"{(expected_payoff/start_cap)*100:.2f}%")
                    kpi4.metric("Win Rate Empirique", f"{win_rate:.1f}%")
                    
                    # --- MATRICE DE CORRELATION ---
                    st.markdown("---")
                    st.subheader("Matrice de Corrélation Historique (HRP)")
                    fig_corr = go.Figure(data=go.Heatmap(
                        z=returns_hist.corr().values,
                        x=returns_hist.columns,
                        y=returns_hist.columns,
                        colorscale='RdBu',
                        zmin=-1, zmax=1
                    ))
                    fig_corr.update_layout(height=400, template="plotly_white")
                    st.plotly_chart(fig_corr, use_container_width=True)
                    
                    # --- STRESS TEST BOOTSTRAPPING (CFD EARLY EXIT) ---
                    st.markdown("---")
                    st.subheader("Stress Test : Simulation Historique (Bootstrapping CFD)")
                    st.markdown("Trajectoires générées par tirage au sort des rendements réels du passé, avec évaluation CFD et Early Exit.")
                    boot_simulations = 1000
                    
                    boot_stock_paths_returns = np.zeros((days, boot_simulations, len(returns_hist.columns)))
                    for sim in range(boot_simulations):
                        random_indices = np.random.randint(0, len(returns_hist), size=days)
                        sampled_returns = returns_hist.iloc[random_indices].values # (days, assets)
                        boot_stock_paths_returns[:, sim, :] = np.exp(np.cumsum(sampled_returns, axis=0))
                        
                    boot_port_equity = np.zeros((days, boot_simulations))
                    total_cash_boot = capital
                    
                    for idx, ticker in enumerate(returns_hist.columns):
                        row = df_port[df_port['Actif'] == ticker]
                        if row.empty: continue
                        row = row.iloc[0]
                        qty = row.get('Qty', 0)
                        direction_str = row['Ordre']
                        if qty <= 0 or 'CASH' in direction_str: continue
                        
                        direction = 1 if 'LONG' in direction_str else -1
                        spot = row['Prix d\'Entrée (Spot)']
                        tp = row['Take Profit']
                        sl = row['Stop Loss']
                        
                        # Déduction immédiate des frais d'entrée ($1.00)
                        alloc = (qty * spot) + 1.00
                        total_cash_boot -= alloc
                        
                        S_paths = spot * boot_stock_paths_returns[:, :, idx]
                        final_prices_boot = S_paths.copy()
                        fees_exit_boot = np.full(boot_simulations, 1.00)
                        
                        # Trailing Stop & Early Exit (Path-dependent) pour Bootstrapping
                        for sim_idx in range(boot_simulations):
                            path = S_paths[:, sim_idx]
                            current_sl = sl
                            
                            for d_idx, p_val in enumerate(path):
                                if direction == 1:
                                    if p_val >= spot + 0.5 * (tp - spot):
                                        current_sl = max(current_sl, spot)
                                    if p_val >= tp or p_val <= current_sl:
                                        final_prices_boot[d_idx:, sim_idx] = p_val
                                        break
                                else:
                                    if p_val <= spot - 0.5 * (spot - tp):
                                        current_sl = min(current_sl, spot)
                                    if p_val <= tp or p_val >= current_sl:
                                        final_prices_boot[d_idx:, sim_idx] = p_val
                                        break
                                
                        pnl_paths_boot = (qty * (final_prices_boot - spot) * direction) - fees_exit_boot
                        boot_port_equity += ((qty * spot) + pnl_paths_boot)
                            
                    boot_port_equity += total_cash_boot
                    boot_equity_paths = np.vstack([np.full((1, boot_simulations), capital), boot_port_equity])
                    
                    fig_boot = go.Figure()
                    for i in range(min(100, boot_simulations)): 
                        fig_boot.add_trace(go.Scatter(x=np.arange(days+1), y=boot_equity_paths[:, i], mode='lines', line=dict(color='gray', width=1), opacity=0.05, showlegend=False))
                        
                    b_p10 = np.percentile(boot_equity_paths, 10, axis=1)
                    b_p50 = np.percentile(boot_equity_paths, 50, axis=1)
                    b_p90 = np.percentile(boot_equity_paths, 90, axis=1)
                    
                    fig_boot.add_trace(go.Scatter(x=np.arange(days+1), y=b_p90, mode='lines', line=dict(color='green', width=3), name='P90 (Optimiste)'))
                    fig_boot.add_trace(go.Scatter(x=np.arange(days+1), y=b_p50, mode='lines', line=dict(color='orange', width=3), name='P50 (Médiane)'))
                    fig_boot.add_trace(go.Scatter(x=np.arange(days+1), y=b_p10, mode='lines', line=dict(color='red', width=3), name='P10 (Krach)'))
                    
                    fig_boot.update_layout(title="Stress Test Historique CFD (1000 Trajectoires)", xaxis_title="Jours", yaxis_title="Capital ($)", template="plotly_white", height=600)
                    st.plotly_chart(fig_boot, use_container_width=True)
                    
            else:
                st.warning("Impossible de générer le portefeuille GEX.")
        except Exception as e:
            st.error(f"Erreur GEX Portfolio Engine: {e}")
