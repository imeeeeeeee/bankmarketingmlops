"""Télécharge le dataset Bank Marketing depuis OpenML -> data/raw/bank_marketing.csv.

À lancer une seule fois, puis versionner le CSV avec `dvc add`.
"""
from sklearn.datasets import fetch_openml

from config import OPENML_COLUMNS, RAW_DATA, TARGET, load_params


def main() -> None:
    p = load_params()["data"]
    bunch = fetch_openml(p["openml_name"], version=p["openml_version"],
                         as_frame=True, parser="liac-arff")
    df = bunch.frame.rename(columns=OPENML_COLUMNS)

    # La cible OpenML "Class" vaut "1" (no) / "2" (yes) -> 0 / 1
    df[TARGET] = (df.pop("Class").astype(str) == "2").astype(int)

    RAW_DATA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_DATA, index=False)
    print(f"{len(df)} lignes, {df.shape[1] - 1} features -> {RAW_DATA}")
    print(f"Taux de souscription : {df[TARGET].mean():.1%}")


if __name__ == "__main__":
    main()
