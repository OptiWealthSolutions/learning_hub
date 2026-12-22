import json

path = '/Users/leolombardini/Projets/learning_hub/projet_trading_options/10_indicateur_prise_position.ipynb'
with open(path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb.get('cells', []):
    if cell.get('cell_type') == 'code':
        source = cell.get('source', [])
        new_source = []
        for line in source:
            new_source.append(line)
            # Find where we filter options
            if "if calls.empty or puts.empty:" in line:
                new_source.append("            print(f\"[{ticker}] Pas d'Open Interest/Volume suffisant.\")\n")
                new_source.append("            continue\n")
                new_source.append("        \n")
                new_source.append("        # FIX SPLIT YFINANCE: Si le spot est très loin des strikes (bug de split)\n")
                new_source.append("        min_strike = min(calls['strike'].min(), puts['strike'].min())\n")
                new_source.append("        if spot_price < min_strike * 0.5 or spot_price > min_strike * 2:\n")
                new_source.append("            print(f\"[{ticker}] Bug API Yahoo Finance détecté (Spot {spot_price:.2f} vs Strikes autour de {min_strike}).\")\n")
                new_source.append("            continue\n")
        
        # We need to only keep the appended lines once and remove the old print/continue that was after if calls.empty
        # Actually it's easier to just rewrite the notebook via a clean script update.
