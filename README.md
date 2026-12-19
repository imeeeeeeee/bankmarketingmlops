# Bank Marketing — pipeline MLOps

Prédire si un client d'une banque portugaise **souscrira à un dépôt à terme** après une campagne
téléphonique (`fetch_openml('bank-marketing')` : 45 211 lignes, 16 features, 11,7 % de « yes »).

Stack du cours : **DVC** (données + pipeline) · **MLflow** (tracking + Model Registry) ·
**FastAPI** (API) · **Docker** (déploiement) · **Evidently** (dérive des données).

```
fetch_openml ─► data/raw (dvc add) ─► prepare ─► train (3 runs MLflow) ─► register (Registry : Production)
                                         │                                        │
                                         └──► drift.py (Evidently)                ▼
                                                                    FastAPI dans Docker
                                                   /health · /predict · /metrics · /drift-report
```

## Tout lancer en une commande

Démarrer Docker Desktop, puis dans PowerShell, depuis ce dossier :

```powershell
.un_all.ps1              # pipeline DVC + API + MLflow UI + démo + rapport de dérive + tests
.un_all.ps1 -SkipTests   # idem sans les tests
.un_all.ps1 -Stop        # arrête tous les conteneurs
```

Si Windows bloque le script : `powershell -ExecutionPolicy Bypass -File .un_all.ps1`.

| Adresse                          | Contenu                                  |
|----------------------------------|------------------------------------------|
| http://localhost:8000/docs       | API (Swagger), descriptions en français  |
| http://localhost:5000            | Interface MLflow : runs et Registry      |
| http://localhost:8000/reports/…  | Rapport Evidently (adresse affichée par le script) |

## Structure

```
bank-marketing-mlops/
├── .dvc/                          # Config DVC (remote local_store -> dvc_store/)
├── data/
│   ├── raw/bank_marketing.csv.dvc # Pointeur DVC du dataset brut
│   └── processed/                 # X_train / X_test / y_train / y_test (sorties DVC)
├── src/
│   ├── config.py      # Chemins, colonnes, params.yaml
│   ├── fetch_data.py  # Téléchargement OpenML (une seule fois)
│   ├── prepare.py     # Preprocessing + split stratifié
│   ├── train.py       # Entraînement des 3 modèles + MLflow
│   ├── register.py    # Meilleur run -> Registry, stage Production
│   └── predict.py     # Chargement depuis le Registry + prédiction
├── main.py            # API FastAPI
├── drift.py           # Script Evidently
├── examples/          # Clients contrastés pour la démo
├── scripts/demo.py    # Démo live contre l'API
├── tests/test_api.py
├── run_all.ps1        # Lance tout le projet en une commande (PowerShell + Docker)
├── models/            # Copie exportée du modèle en Production (sortie DVC)
├── mlruns/            # Base MLflow locale (non commitée)
├── params.yaml        # Hyperparamètres versionnés
├── dvc.yaml / dvc.lock
├── Dockerfile / docker-compose.yml
├── Dockerfile.dev     # Environnement de dev (DVC + tests) en conteneur
└── requirements.txt / requirements-dev.txt
```

## Choix de modélisation

- **`duration` est retirée.** La durée de l'appel n'est connue qu'*après* l'appel, et elle détermine
  presque la cible (fuite de données). Sans elle, le modèle sert vraiment à décider **qui appeler**.
- **Classes déséquilibrées (11,7 % de « yes »).** L'accuracy est trompeuse : prédire « no » pour tout
  le monde donne 88 %. Le meilleur modèle est donc choisi sur le **ROC-AUC**, et on suit aussi
  precision, recall et F1. La régression logistique et la random forest utilisent `class_weight="balanced"`.
- **Pipeline scikit-learn.** `StandardScaler` et `OneHotEncoder(handle_unknown="ignore")` sont dans le
  modèle loggé. L'API reçoit donc les données brutes, sans prétraitement à dupliquer.

### Résultats (jeu de test, 20 %)

| Run MLflow          | ROC-AUC   | F1    | Precision | Recall | Accuracy |
|---------------------|-----------|-------|-----------|--------|----------|
| logistic_regression | 0.773     | 0.379 | 0.270     | 0.631  | 0.757    |
| random_forest       | 0.801     | 0.453 | 0.364     | 0.599  | 0.831    |
| **gradient_boosting** | **0.807** | 0.333 | 0.611     | 0.229  | 0.893    |

Le Gradient Boosting a le meilleur ROC-AUC : c'est lui qui classe le mieux les clients, du plus
probable au moins probable, ce qui sert à prioriser les appels. Il passe en **Production** dans le
Registry. Avec un seuil de 0,5, il est prudent (precision 61 %, recall 23 %). Pour toucher plus de
souscripteurs, on peut baisser le seuil ou trier les clients par probabilité.

## Installation

Versions du TP2 du cours (Python 3.11), avec un écart : **pydantic 1.10** au lieu de 2.5.0.
`evidently==0.4.15` exige pydantic<2, donc les deux versions du cours ne peuvent pas cohabiter.

**Local (Python 3.11)**

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac : source .venv/bin/activate
pip install -r requirements-dev.txt
```

**Ou dans Docker, sans installer Python**

```bash
docker compose --profile dev build dev
docker compose run --rm dev dvc repro   # n'importe quelle commande : dvc, python, pytest...
```

## 1. Données + DVC

```bash
git init && dvc init
python src/fetch_data.py                    # -> data/raw/bank_marketing.csv
dvc add data/raw/bank_marketing.csv
git add data/raw/bank_marketing.csv.dvc data/raw/.gitignore
dvc remote add -d local_store dvc_store     # remote local (S3 en prod)
dvc push
```

Après un `git clone` : `dvc pull` récupère les données depuis le remote.

## 2. Pipeline reproductible

```bash
dvc repro          # prepare -> train -> register -> drift
dvc dag            # graphe des étapes
dvc metrics show   # métriques du meilleur modèle
dvc status         # "Data and pipelines are up to date."
```

| Étape      | Ce qu'elle fait                                                              |
|------------|------------------------------------------------------------------------------|
| `prepare`  | retire `duration` et les doublons, split train/test stratifié 80/20 → `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv` |
| `train`    | Logistic Regression, Random Forest, Gradient Boosting → **3 runs MLflow** + `metrics/scores.json` |
| `register` | meilleur run (ROC-AUC) → `BankMarketingModel` en stage **Production**, versions précédentes → *Archived* |
| `drift`    | `drift.py` → `reports/drift_report.html`                                     |

Si on modifie un hyperparamètre dans `params.yaml`, `dvc repro` ne relance que les étapes concernées.
`dvc params diff` et `dvc metrics diff` comparent avec le commit précédent.

## 3. MLflow

```bash
mlflow ui                          # -> http://localhost:5000
# ou : docker compose --profile dev up mlflow
python src/predict.py              # charge models:/BankMarketingModel/Production
```

- L'experiment `bank_marketing_classification` contient 3 runs, avec les paramètres, les métriques et le modèle.
- Dans l'onglet **Models**, `BankMarketingModel` a sa dernière version en stage **Production**.

## 4. API FastAPI

```bash
python main.py                     # -> http://localhost:8000/docs
```

| Endpoint            | Description                                                     |
|---------------------|-----------------------------------------------------------------|
| `GET /health`       | 200 + état du modèle                                            |
| `POST /predict`     | prédiction `oui`/`non` + probabilité de souscription            |
| `GET /metrics`      | stats des N dernières prédictions : min, max, moyenne, part de `oui` (bonus) |
| `GET /drift-report` | génère le rapport Evidently, renvoie son chemin et son `url`    |
| `GET /reports/...`  | rapport HTML lisible dans le navigateur                         |
| `GET /model-info`   | version et type du modèle servi                                 |

Le modèle est chargé une seule fois au démarrage (`@app.on_event('startup')`) depuis
`models:/BankMarketingModel/Production`. Les entrées sont validées par Pydantic : une valeur hors
catégorie renvoie une **422**, avec un message en français pour chaque champ en erreur.

Les clés JSON reprennent celles du cours quand il en donne (`message`, `status`, `model`,
`prediction`, `model_name`) ; les autres sont en français. Les valeurs des champs catégoriels
(`job`, `month`...) restent celles du jeu de données d'origine, car le modèle a appris avec elles.

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d @examples/client_tres_probable.json
# {"prediction":"oui","probabilite":0.913,"model_name":"BankMarketingModel"}
```

Tests : `pytest -q`

## 5. Docker

```bash
docker build -t bank-api:v1 .
docker run -p 8000:8000 -v $(pwd)/mlruns:/app/mlruns bank-api:v1
# ou : docker compose up --build   (API + service evidently)
```

Avec `-v mlruns`, l'API lit le Registry. Sans ce montage, elle utilise la copie exportée par
l'étape `register` (`models/production_model/`), embarquée dans l'image. `docker run` fonctionne
donc dans les deux cas.

## 6. Démo — prédictions contrastées

```bash
python scripts/demo.py
```

| Profil (`examples/`)     | Client                                                                                          | Probabilité | Prédiction |
|--------------------------|-------------------------------------------------------------------------------------------------|-------------|------------|
| `client_tres_probable`   | 28 ans, management, célibataire, études sup., mobile, septembre, 1 appel, **campagne précédente réussie** | **91,3 %**  | oui        |
| `client_incertain`       | 35 ans, admin., célibataire, mobile, mars, 1 appel, jamais contacté                              | **60,0 %**  | oui        |
| `client_tres_improbable` | 38 ans, ouvrier, marié, primaire, crédit immo, solde 0 €, contact inconnu, mai, **25 appels**   | **1,1 %**   | non        |

Ce que le modèle a appris :
- Un **succès lors d'une campagne précédente** est le signal le plus fort.
- **Relancer un client 25 fois** ne marche pas.
- Le **mois** compte beaucoup. Le même client passe de 33 % en octobre à 60 % en mars.

## 7. Monitoring — Evidently

- `python drift.py` prend le train comme référence. Le jeu courant est le test avec
  **`balance + 5000`** (dérive simulée, configurable dans `params.yaml > drift`). Résultat : la
  dérive est détectée sur `balance` (1 feature sur 15), et le rapport va dans `reports/drift_report.html`.
- `GET /drift-report` génère le même rapport depuis l'API. Après au moins 50 appels à `/predict`,
  `?source=reelle` compare les vraies requêtes reçues au jeu d'entraînement.
- Règle d'alerte du cours : il y a dérive du dataset si plus de 30 à 50 % des features dérivent. Ici,
  une seule feature dérive, donc `dataset_drift=false`, mais `balance` est bien signalée.
