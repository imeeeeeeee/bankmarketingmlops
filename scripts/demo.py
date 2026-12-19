"""Démo live : envoie les 3 profils de examples/ à l'API et affiche les prédictions.

Utilisation : python scripts/demo.py [URL]   (par défaut http://localhost:8000)
Uniquement la bibliothèque standard -> fonctionne sans installer les dépendances du projet.
"""
import json
import sys
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
ORDRE = ["client_tres_probable", "client_incertain", "client_tres_improbable"]

with urllib.request.urlopen(f"{URL}/health") as r:
    sante = json.load(r)
print(f"API : {sante['status']} | modèle {sante['model']} chargé depuis {sante['source_du_modele']}\n")

for nom in ORDRE:
    client = json.loads((EXAMPLES / f"{nom}.json").read_text(encoding="utf-8"))
    req = urllib.request.Request(f"{URL}/predict", data=json.dumps(client).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        res = json.load(r)
    barre = "#" * round(res["probabilite"] * 40)
    decision = "souscrit" if res["prediction"] == "oui" else "ne souscrit pas"
    print(f"{nom:24s} {res['probabilite']:6.1%}  {barre:<40s} -> {decision}")
    print(f"   {client['age']} ans, métier={client['job']}, contact={client['contact']}, "
          f"mois={client['month']}, appels={client['campaign']}, "
          f"campagne précédente={client['poutcome']}\n")
