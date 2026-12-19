"""Rapport Evidently de dérive des données.

Référence = données d'entraînement (X_train).
Courant   = données de test avec une dérive simulée (params.yaml > drift),
            ou les requêtes reçues par l'API (/drift-report?source=live).
"""
import sys
from pathlib import Path

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.report import Report

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from config import (  # noqa: E402
    CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, REPORTS_DIR, X_TEST, X_TRAIN, load_params,
)

COLUMN_MAPPING = ColumnMapping(
    numerical_features=NUMERIC_FEATURES,
    categorical_features=CATEGORICAL_FEATURES,
    target=None, prediction=None,
)


def simulate_drift(df: pd.DataFrame, feature: str, shift: float) -> pd.DataFrame:
    drifted = df.copy()
    drifted[feature] = drifted[feature] + shift  # Drift artificiel !
    return drifted


def build_report(reference: pd.DataFrame, current: pd.DataFrame, out_path: Path) -> dict:
    """Génère le rapport HTML et renvoie le résumé de la dérive."""
    report = Report(metrics=[
        DataDriftPreset(),    # Drift de chaque feature
        DataQualityPreset(),  # Qualité des données
    ])
    report.run(reference_data=reference, current_data=current, column_mapping=COLUMN_MAPPING)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(out_path))

    result = report.as_dict()["metrics"][0]["result"]
    return {
        "derive_du_dataset": result["dataset_drift"],
        "features_en_derive": result["number_of_drifted_columns"],
        "nombre_de_features": result["number_of_columns"],
        "rapport": str(out_path.relative_to(out_path.parent.parent)),
    }


def main() -> None:
    p = load_params()["drift"]
    reference = pd.read_csv(X_TRAIN)[FEATURES]
    current = simulate_drift(pd.read_csv(X_TEST)[FEATURES], p["feature"], p["shift"])

    # Nom du fichier en argument optionnel (le service docker-compose écrit drift_compose.html)
    out_name = sys.argv[1] if len(sys.argv) > 1 else "drift_report.html"
    summary = build_report(reference, current, REPORTS_DIR / out_name)
    print(f"Dérive simulée sur '{p['feature']}' (+{p['shift']})")
    print(f"Rapport généré : {summary['rapport']}")
    print(f"Features en dérive : {summary['features_en_derive']}/{summary['nombre_de_features']}")
    print(f"Dérive du dataset détectée : {'oui' if summary['derive_du_dataset'] else 'non'}")


if __name__ == "__main__":
    main()
