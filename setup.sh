#!/usr/bin/env bash

# setup.sh - Création de l'environnement Python et installation des dépendances
# pour l'analyse du Gamma Exposure (GEX)

set -e  # Arrêt en cas d'erreur

echo "=== Création de l'environnement virtuel Python ==="

# Vérifier que Python 3 est installé
if ! command -v python3 &> /dev/null; then
    echo "Erreur : Python 3 n'est pas installé."
    exit 1
fi

# Vérifier la disponibilité du module venv
python3 -c "import venv" 2>/dev/null || {
    echo "Le module python3-venv n'est pas installé. Installation..."
    sudo apt update && sudo apt install -y python3-venv
}

# Créer l'environnement virtuel (nom : .venv)
python3 -m venv .venv

# Activer l'environnement
source .venv/bin/activate

# Mettre à jour pip
echo "=== Mise à jour de pip ==="
python -m pip install --upgrade pip

# Installer les dépendances
echo "=== Installation des dépendances ==="
pip install numpy scipy pandas yfinance matplotlib jupyterlab

# Afficher les versions installées
echo "=== Versions installées ==="
python -c "import numpy, scipy, pandas, yfinance, matplotlib; print(f'numpy {numpy.__version__}'); print(f'scipy {scipy.__version__}'); print(f'pandas {pandas.__version__}'); print(f'yfinance {yfinance.__version__}'); print(f'matplotlib {matplotlib.__version__}')"

echo "=== Environnement prêt ==="
echo "Pour activer l'environnement, exécutez : source .venv/bin/activate"