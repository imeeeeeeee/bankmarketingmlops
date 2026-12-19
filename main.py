"""API FastAPI — prédiction de souscription à un dépôt à terme (Bank Marketing)."""
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi import FastAPI, HTTPException, Query, Request  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from config import (  # noqa: E402
    FEATURES, PRODUCTION_MODEL_DIR, REPORTS_DIR, X_TEST, X_TRAIN, load_params, tracking_uri,
)
from drift import build_report, simulate_drift  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(message)s")
logger = logging.getLogger("api")

PARAMS = load_params()
MODEL_NAME = PARAMS["mlflow"]["model_name"]
MODEL_STAGE = "Production"
MIN_LIVE_SAMPLES = 50
SEUIL = 0.5  # Seuil de décision : probabilité >= 0,5 -> le client souscrit

DESCRIPTION = """
Prédit si un client d'une banque portugaise **souscrira à un dépôt à terme** après une campagne
de marketing téléphonique (jeu de données OpenML `bank-marketing`).

* **/health** : état de l'API et du modèle
* **/predict** : probabilité de souscription d'un client
* **/metrics** : statistiques des dernières prédictions
* **/drift-report** : rapport Evidently de dérive des données

Les valeurs des champs catégoriels (`job`, `month`...) sont celles du jeu de données d'origine
(en anglais) : le modèle a été entraîné avec ces valeurs.
"""

TAGS = [
    {"name": "Supervision", "description": "État de l'API et du modèle servi"},
    {"name": "Prédiction", "description": "Prédiction de souscription d'un client"},
    {"name": "Monitoring", "description": "Statistiques des prédictions et dérive des données"},
]

app = FastAPI(title="API Bank Marketing", version="1.0.0", description=DESCRIPTION,
              openapi_tags=TAGS)

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/reports", StaticFiles(directory=str(REPORTS_DIR), html=True), name="reports")

model = None
model_source = None
reference_data = None           # Données de référence (train) pour Evidently
prediction_log: list[dict] = []  # Buffer des prédictions en mémoire


@app.on_event("startup")  # Chargement du modèle une seule fois au démarrage
async def load_model():
    global model, model_source, reference_data
    mlflow.set_tracking_uri(tracking_uri())
    uri = f"models:/{MODEL_NAME}/{MODEL_STAGE}"
    try:
        logger.info(f"Chargement du modèle : {uri}")
        model = mlflow.sklearn.load_model(uri)
        model_source = uri
    except Exception as exc:
        # Registry inaccessible (ex. conteneur sans mlruns monté) -> copie exportée par DVC
        logger.warning(f"Registry indisponible ({exc}) -> copie locale {PRODUCTION_MODEL_DIR}")
        model = mlflow.sklearn.load_model(str(PRODUCTION_MODEL_DIR))
        model_source = str(PRODUCTION_MODEL_DIR)
    reference_data = pd.read_csv(X_TRAIN)[FEATURES]
    logger.info("Modèle chargé avec succès")


# --- Erreurs de validation (422) en français ---------------------------------------------
def message_fr(err: dict) -> str:
    t, ctx = err.get("type", ""), err.get("ctx", {})
    if t == "value_error.missing":
        return "champ obligatoire manquant"
    if t == "value_error.const" or "permitted" in ctx:
        valeurs = ", ".join(map(str, ctx.get("permitted", [])))
        return f"valeur non autorisée. Valeurs possibles : {valeurs}"
    if t == "value_error.number.not_ge":
        return f"doit être supérieur ou égal à {ctx['limit_value']}"
    if t == "value_error.number.not_le":
        return f"doit être inférieur ou égal à {ctx['limit_value']}"
    if t == "type_error.integer":
        return "doit être un nombre entier"
    if t == "type_error.float":
        return "doit être un nombre"
    return "valeur invalide"


@app.exception_handler(RequestValidationError)
async def erreur_validation(request: Request, exc: RequestValidationError):
    erreurs = [{"champ": ".".join(str(x) for x in e["loc"] if x != "body"),
                "erreur": message_fr(e)} for e in exc.errors()]
    return JSONResponse(status_code=422,
                        content={"message": "Données d'entrée invalides", "erreurs": erreurs})


# --- Schémas Pydantic ----------------------------------------------------------------------
class ClientFeatures(BaseModel):
    age: int = Field(..., ge=18, le=100, description="Âge du client", example=41)
    job: Literal["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
                 "self-employed", "services", "student", "technician", "unemployed",
                 "unknown"] = Field(
        ..., description="Métier (blue-collar = ouvrier, housemaid = employé(e) de maison, "
                         "self-employed = indépendant, retired = retraité, unknown = inconnu)",
        example="management")
    marital: Literal["divorced", "married", "single"] = Field(
        ..., description="Situation familiale (divorced = divorcé, married = marié, "
                         "single = célibataire)", example="married")
    education: Literal["primary", "secondary", "tertiary", "unknown"] = Field(
        ..., description="Niveau d'études (primary = primaire, secondary = secondaire, "
                         "tertiary = supérieur)", example="tertiary")
    default: Literal["no", "yes"] = Field(
        ..., description="Défaut de paiement sur un crédit (yes = oui, no = non)", example="no")
    balance: float = Field(..., description="Solde annuel moyen du compte (€)", example=1500)
    housing: Literal["no", "yes"] = Field(
        ..., description="Crédit immobilier en cours (yes = oui, no = non)", example="no")
    loan: Literal["no", "yes"] = Field(
        ..., description="Crédit à la consommation en cours (yes = oui, no = non)", example="no")
    contact: Literal["cellular", "telephone", "unknown"] = Field(
        ..., description="Type de contact (cellular = mobile, telephone = fixe, "
                         "unknown = inconnu)", example="cellular")
    day: int = Field(..., ge=1, le=31, description="Jour du mois du dernier contact", example=15)
    month: Literal["jan", "feb", "mar", "apr", "may", "jun",
                   "jul", "aug", "sep", "oct", "nov", "dec"] = Field(
        ..., description="Mois du dernier contact (abréviation anglaise : jan ... dec)",
        example="oct")
    campaign: int = Field(..., ge=1, description="Nombre de contacts pendant cette campagne",
                          example=1)
    pdays: int = Field(..., ge=-1, description="Jours depuis le dernier contact "
                                               "d'une campagne précédente (-1 = jamais contacté)",
                       example=-1)
    previous: int = Field(..., ge=0, description="Nombre de contacts avant cette campagne",
                          example=0)
    poutcome: Literal["failure", "other", "success", "unknown"] = Field(
        ..., description="Résultat de la campagne précédente (success = succès, "
                         "failure = échec, other = autre, unknown = inconnu)", example="unknown")


class PredictionResponse(BaseModel):
    prediction: str      # "oui" : le client va souscrire / "non"
    probabilite: float   # Probabilité de souscription (entre 0 et 1)
    model_name: str      # Nom du modèle utilisé


# --- Routes --------------------------------------------------------------------------------
@app.get("/", tags=["Supervision"], summary="Accueil")
def root():
    return {"message": "L'API Bank Marketing est en ligne !", "documentation": "/docs"}


@app.get("/health", tags=["Supervision"], summary="État de l'API (health check)")
def health():
    """Health check : utilisé par Docker (HEALTHCHECK) et Kubernetes."""
    return {"status": "ok", "model": MODEL_NAME, "modele_charge": model is not None,
            "source_du_modele": model_source}


@app.get("/model-info", tags=["Supervision"], summary="Informations sur le modèle servi")
def model_info():
    info_file = PRODUCTION_MODEL_DIR / "registry_info.json"
    info = json.loads(info_file.read_text()) if info_file.exists() else {}
    return {"model_name": MODEL_NAME, "source_du_modele": model_source,
            "version": info.get("version"), "type_de_modele": info.get("model_type"),
            "run_id": info.get("run_id"), "stage": MODEL_STAGE}


@app.post("/predict", response_model=PredictionResponse, tags=["Prédiction"],
          summary="Prédire la souscription d'un client")
def predict(features: ClientFeatures):
    """Renvoie la probabilité que le client souscrive un dépôt à terme.
    Le client est prédit « oui » si la probabilité est supérieure ou égale à 0,5."""
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    row = features.dict()
    X = pd.DataFrame([row])[FEATURES]
    proba = float(model.predict_proba(X)[0, 1])
    prediction_log.append({**row, "probabilite": proba})  # Log pour le monitoring
    logger.info(f"Prédiction : {proba:.4f} pour l'entrée : {row}")
    return PredictionResponse(prediction="oui" if proba >= SEUIL else "non",
                              probabilite=round(proba, 4), model_name=MODEL_NAME)


@app.get("/metrics", tags=["Monitoring"], summary="Statistiques des dernières prédictions")
def metrics(n: int = Query(100, ge=1, description="Nombre de dernières prédictions à analyser")):
    """Statistiques des N dernières prédictions (bonus du TP)."""
    last = [p["probabilite"] for p in prediction_log[-n:]]
    if not last:
        return {"nombre_de_predictions": 0, "message": "Aucune prédiction pour l'instant"}
    return {"nombre_de_predictions": len(last), "probabilite_min": min(last),
            "probabilite_max": max(last), "probabilite_moyenne": sum(last) / len(last),
            "part_de_oui": sum(p >= SEUIL for p in last) / len(last)}


@app.get("/drift-report", tags=["Monitoring"], summary="Générer le rapport de dérive Evidently")
def drift_report(source: Literal["simulee", "reelle"] = Query(
        "simulee", description="simulee : jeu de test avec dérive simulée (params.yaml > drift) ; "
                               "reelle : requêtes reçues par /predict (50 minimum)")):
    """Génère le rapport Evidently et renvoie son chemin.
    Le rapport s'ouvre dans le navigateur via l'adresse renvoyée dans `url`."""
    if source == "reelle":
        if len(prediction_log) < MIN_LIVE_SAMPLES:
            return {"status": "donnees_insuffisantes",
                    "message": f"Pas assez de prédictions : {len(prediction_log)}/{MIN_LIVE_SAMPLES}"}
        current = pd.DataFrame(prediction_log)[FEATURES]
    else:
        d = PARAMS["drift"]
        current = simulate_drift(pd.read_csv(X_TEST)[FEATURES], d["feature"], d["shift"])

    filename = f"drift_{source}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
    summary = build_report(reference_data, current, REPORTS_DIR / filename)
    return {"status": "ok", "source": source, **summary, "url": f"/reports/{filename}"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
