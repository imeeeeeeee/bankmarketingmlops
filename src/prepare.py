"""Étape DVC `prepare` : nettoyage + split train/test stratifié."""
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    FEATURES, PROCESSED_DIR, RAW_DATA, TARGET, X_TEST, X_TRAIN, Y_TEST, Y_TRAIN, load_params,
)


def main() -> None:
    p = load_params()["data"]
    df = pd.read_csv(RAW_DATA)

    # "duration" n'est connue qu'après l'appel -> fuite de cible
    df = df.drop(columns=[c for c in p["drop_columns"] if c in df.columns])
    df = df.drop_duplicates()

    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=p["test_size"],
        random_state=p["random_state"], stratify=df[TARGET],
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(X_TRAIN, index=False)
    X_test.to_csv(X_TEST, index=False)
    y_train.to_csv(Y_TRAIN, index=False)
    y_test.to_csv(Y_TEST, index=False)
    print(f"Jeu d'entraînement : {len(X_train)} lignes | Jeu de test : {len(X_test)} lignes")


if __name__ == "__main__":
    main()
