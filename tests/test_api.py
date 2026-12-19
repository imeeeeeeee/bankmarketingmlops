"""Tests de l'API (nécessitent un modèle entraîné : lancer `dvc repro` avant)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402


def charger(nom):
    return json.loads((ROOT / "examples" / f"{nom}.json").read_text(encoding="utf-8"))


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["modele_charge"] is True


def test_predictions_contrastees():
    with TestClient(app) as client:
        haut = client.post("/predict", json=charger("client_tres_probable")).json()
        bas = client.post("/predict", json=charger("client_tres_improbable")).json()
        assert haut["prediction"] == "oui" and haut["probabilite"] > 0.7
        assert bas["prediction"] == "non" and bas["probabilite"] < 0.1


def test_predict_entree_invalide():
    with TestClient(app) as client:
        r = client.post("/predict", json={**charger("client_incertain"), "month": "foo"})
        assert r.status_code == 422
        assert r.json()["erreurs"][0]["champ"] == "month"


def test_metrics():
    with TestClient(app) as client:
        client.post("/predict", json=charger("client_incertain"))
        body = client.get("/metrics").json()
        assert body["nombre_de_predictions"] >= 1 and 0 <= body["probabilite_moyenne"] <= 1


def test_drift_report():
    with TestClient(app) as client:
        body = client.get("/drift-report").json()
        assert body["status"] == "ok"
        assert body["features_en_derive"] >= 1
        r = client.get(body["url"])
        assert r.status_code == 200 and "evidently" in r.text.lower()
