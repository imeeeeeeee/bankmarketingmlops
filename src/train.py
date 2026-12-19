"""Étape DVC `train` : entraîne 3 modèles, chacun loggé comme un run MLflow."""
import json

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    CATEGORICAL_FEATURES, METRICS_DIR, NUMERIC_FEATURES, TARGET,
    X_TEST, X_TRAIN, Y_TEST, Y_TRAIN, load_params, tracking_uri,
)


DESCRIPTIONS = {
    "logistic_regression": "Régression logistique (modèle de référence, simple et interprétable), "
                           "class_weight=balanced pour compenser les 11,7 % de « yes ».",
    "random_forest": "Forêt aléatoire de 200 arbres, class_weight=balanced.",
    "gradient_boosting": "Gradient Boosting : 200 arbres peu profonds construits successivement.",
}


def build_estimator(name: str, hp: dict, seed: int):
    if name == "logistic_regression":
        return LogisticRegression(class_weight="balanced", **hp)
    if name == "random_forest":
        return RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=seed, **hp)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=seed, **hp)
    raise ValueError(f"Modèle inconnu : {name}")


def build_pipeline(estimator) -> Pipeline:
    """Prétraitement + modèle dans un seul objet : l'API reçoit les données brutes."""
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def evaluate(model, X, y) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y, proba),
        "f1": f1_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "accuracy": accuracy_score(y, pred),
    }


def main() -> None:
    params = load_params()
    seed = params["data"]["random_state"]
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(params["mlflow"]["experiment_name"])

    X_train, X_test = pd.read_csv(X_TRAIN), pd.read_csv(X_TEST)
    y_train, y_test = pd.read_csv(Y_TRAIN)[TARGET], pd.read_csv(Y_TEST)[TARGET]

    results = {}
    for name, hp in params["models"].items():
        with mlflow.start_run(run_name=name) as run:
            model = build_pipeline(build_estimator(name, hp, seed))
            model.fit(X_train, y_train)
            metrics = evaluate(model, X_test, y_test)

            mlflow.set_tag("mlflow.note.content", DESCRIPTIONS[name])  # Description du run
            mlflow.log_param("model_type", name)
            mlflow.log_params(hp)
            mlflow.log_metrics(metrics)
            # Signature inférée sur un échantillon (MLflow 2.10 est très lent sur 9 000 lignes)
            sample = X_test.head(100)
            mlflow.sklearn.log_model(
                model, "model",
                signature=infer_signature(sample, model.predict(sample)),
                input_example=X_test.head(3),
            )
            results[name] = {"run_id": run.info.run_id, **metrics}
            print(f"Run {name:20s} | " + " | ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    sel = params["mlflow"]["selection_metric"]
    best = max(results, key=lambda n: results[n][sel])
    print(f"\nMeilleur modèle ({sel}) : {best}")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_DIR / "scores.json", "w") as f:
        json.dump({"best_model": best, **{k: v for k, v in results[best].items() if k != "run_id"}},
                  f, indent=2)
    with open(METRICS_DIR / "runs.json", "w") as f:
        json.dump({"best_model": best, "runs": results}, f, indent=2)


if __name__ == "__main__":
    main()
