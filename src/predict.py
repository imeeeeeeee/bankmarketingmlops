"""Charge le modèle depuis le Registry (stage Production) et prédit 2 clients contrastés."""
import json

import mlflow
import mlflow.sklearn
import pandas as pd

from config import FEATURES, ROOT, load_params, tracking_uri

mlflow.set_tracking_uri(tracking_uri())
model_name = load_params()["mlflow"]["model_name"]
model = mlflow.sklearn.load_model(f"models:/{model_name}/Production")

for name in ["client_tres_probable", "client_tres_improbable"]:
    client = json.loads((ROOT / "examples" / f"{name}.json").read_text(encoding="utf-8"))
    proba = model.predict_proba(pd.DataFrame([client])[FEATURES])[0, 1]
    print(f"{name:24s} probabilité de souscription : {proba:.1%}")
