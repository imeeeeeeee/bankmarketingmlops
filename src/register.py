"""Étape DVC `register` : enregistre le meilleur run dans le Model Registry,
le passe en stage Production (anciennes versions -> Archived), et exporte une
copie autonome dans models/production_model/ (embarquée dans l'image Docker)."""
import json
import shutil

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from config import METRICS_DIR, PRODUCTION_MODEL_DIR, load_params, tracking_uri


def main() -> None:
    params = load_params()
    model_name = params["mlflow"]["model_name"]
    mlflow.set_tracking_uri(tracking_uri())
    client = MlflowClient()

    with open(METRICS_DIR / "runs.json") as f:
        runs = json.load(f)
    best_name = runs["best_model"]
    run_id = runs["runs"][best_name]["run_id"]

    mv = mlflow.register_model(f"runs:/{run_id}/model", model_name)
    client.transition_model_version_stage(
        name=model_name, version=mv.version, stage="Production",
        archive_existing_versions=True,
    )
    client.update_registered_model(
        name=model_name,
        description="Prédit la probabilité qu'un client souscrive un dépôt à terme "
                    "(Bank Marketing). Meilleur run choisi sur le ROC-AUC.")
    client.update_model_version(
        name=model_name, version=mv.version,
        description=f"Modèle {best_name} passé en Production automatiquement par l'étape DVC register.")
    print(f"{model_name} version {mv.version} ({best_name}) -> stage Production")

    model = mlflow.sklearn.load_model(f"models:/{model_name}/Production")
    if PRODUCTION_MODEL_DIR.exists():
        shutil.rmtree(PRODUCTION_MODEL_DIR)
    mlflow.sklearn.save_model(model, str(PRODUCTION_MODEL_DIR))
    (PRODUCTION_MODEL_DIR / "registry_info.json").write_text(json.dumps({
        "model_name": model_name, "version": int(mv.version),
        "model_type": best_name, "run_id": run_id,
    }, indent=2))
    print(f"Modèle exporté -> {PRODUCTION_MODEL_DIR}")


if __name__ == "__main__":
    main()
