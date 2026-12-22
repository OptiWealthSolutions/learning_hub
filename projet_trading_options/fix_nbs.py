import json

# Fix NB5
path5 = '/Users/leolombardini/Projets/learning_hub/projet_trading_options/05_volatilite_implicite_surface.ipynb'
with open(path5, 'r', encoding='utf-8') as f:
    nb5 = json.load(f)

for cell in nb5.get('cells', []):
    if cell.get('cell_type') == 'code':
        source = cell.get('source', [])
        for i, line in enumerate(source):
            if "ax.set_ylabel('Jours à l'échéance (T)')" in line:
                source[i] = line.replace("ax.set_ylabel('Jours à l'échéance (T)')", 'ax.set_ylabel("Jours à l\'échéance (T)")')

with open(path5, 'w', encoding='utf-8') as f:
    json.dump(nb5, f, indent=1)

# Fix NB2
path2 = '/Users/leolombardini/Projets/learning_hub/projet_trading_options/02_black_scholes_grecs.ipynb'
with open(path2, 'r', encoding='utf-8') as f:
    nb2 = json.load(f)

for cell in nb2.get('cells', []):
    if cell.get('cell_type') == 'code':
        source = cell.get('source', [])
        for i, line in enumerate(source):
            if "vol_slider = widgets.FloatSlider(" in line:
                source[i] = line.replace("description='Vol ($\sigma$):'", "description='Vol ($\\sigma$):'")

with open(path2, 'w', encoding='utf-8') as f:
    json.dump(nb2, f, indent=1)

print("Notebooks fixed.")
