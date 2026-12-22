import os
import requests
import datetime

api_key = os.environ.get("LSE_API_KEY", "")
# Si on n'a pas la clé API, on va juste vérifier si le swagger ou l'endpoint supporte "date" en mockant. 
# En réalité, on ne peut pas interroger l'API sans la clé de l'utilisateur.

# Mais on sait pertinemment qu'une API REST gratuite ne donne jamais 5 ans de chaînes d'options (c'est des terabytes de données).
# Si le user veut baser le backtest sur le GEX, c'est impossible sans la data.
