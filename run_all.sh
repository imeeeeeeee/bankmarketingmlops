#!/usr/bin/env bash
# Lance tout le projet de bout en bout (Docker uniquement) — version macOS/Linux de run_all.ps1.
# Utilisation (depuis le dossier du projet) :  ./run_all.sh
#   --skip-tests : ne lance pas les tests pytest
#   --stop       : arrête les conteneurs et quitte
# Dépendances : docker, curl, plutil (fourni avec macOS) pour lire le JSON.

set -u
cd "$(dirname "$0")"

# Sur macOS, le port 5000 est pris par le récepteur AirPlay : MLflow UI est exposé sur 5001
export MLFLOW_PORT="${MLFLOW_PORT:-5001}"

SKIP_TESTS=0
STOP=0
for arg in "$@"; do
    case "$arg" in
        --skip-tests|-SkipTests) SKIP_TESTS=1 ;;
        --stop|-Stop)            STOP=1 ;;
        *) echo "Option inconnue : $arg (options : --skip-tests, --stop)"; exit 2 ;;
    esac
done

CYAN=$'\033[36m'; GRAY=$'\033[90m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'; RED=$'\033[31m'; RESET=$'\033[0m'

etape() { printf '\n%s=== %s ===%s\n' "$CYAN" "$1" "$RESET"; }
info()  { printf '%s%s%s\n' "$GRAY" "$1" "$RESET"; }
ok()    { printf '%s[OK] %s%s\n' "$GREEN" "$1" "$RESET"; }
echec() { printf '%s[ECHEC] %s%s\n' "$RED" "$1" "$RESET"; }
lancer() {
    local description="$1"; shift
    printf '%s-> %s%s\n' "$YELLOW" "$description" "$RESET"
    printf '%s   commande : %s%s\n' "$GRAY" "$*" "$RESET"
    "$@"
    local code=$?
    if [ $code -ne 0 ]; then
        echec "$description (code $code)"
        exit 1
    fi
}

# Lit une clé d'un fichier JSON (plutil est inclus dans macOS)
json() { plutil -extract "$2" raw -o - "$1" 2>/dev/null; }

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

if [ $STOP -eq 1 ]; then
    etape "Arrêt des conteneurs"
    lancer "Arrêt de l'API et de MLflow" docker compose --profile dev down
    ok "Tous les conteneurs sont arrêtés."
    exit 0
fi

etape "0. Vérification de Docker"
if ! docker info >/dev/null 2>&1; then
    echec "Docker n'est pas démarré : lance Docker Desktop puis relance le script."
    exit 1
fi
ok "Docker est démarré."

etape "1. Construction de l'image Docker de développement"
lancer "Image de développement (DVC, MLflow, pytest)" docker compose --profile dev build --quiet dev
ok "Image bank-marketing-dev prête."

etape "2. Pipeline DVC : prepare -> train -> register -> drift"
if [ ! -f "data/raw/bank_marketing.csv" ]; then
    lancer "Récupération des données depuis le remote DVC" docker compose run --rm dev dvc pull
else
    info "Données brutes déjà présentes (data/raw/bank_marketing.csv)."
fi
lancer "Exécution du pipeline (les étapes inchangées sont sautées)" docker compose run --rm dev dvc repro
lancer "Vérification que tout est à jour (dvc status)" docker compose run --rm dev dvc status
ok "Pipeline reproductible et à jour."

S=metrics/scores.json
info "Meilleur modèle : $(json $S best_model)"
info "$(printf '  ROC-AUC = %.3f   F1 = %.3f   précision = %.3f   rappel = %.3f   accuracy = %.3f' \
    "$(json $S roc_auc)" "$(json $S f1)" "$(json $S precision)" "$(json $S recall)" "$(json $S accuracy)")"

etape "3. Démarrage de l'API (port 8000) et de l'interface MLflow (port $MLFLOW_PORT)"
# L'image de l'API est construite APRÈS dvc repro : elle embarque le modèle exporté à jour
lancer "Construction de l'image de l'API FastAPI" docker compose build --quiet api
lancer "Démarrage de l'API" docker compose up -d --force-recreate api
lancer "Démarrage de MLflow UI" docker compose --profile dev up -d mlflow

printf 'Attente de la réponse de l'"'"'API'
PRET=0
for _ in $(seq 1 60); do
    if curl -sf --max-time 2 http://localhost:8000/health -o "$TMP/health.json"; then
        PRET=1; break
    fi
    printf '.'; sleep 2
done
echo
if [ $PRET -ne 1 ]; then
    echec "L'API ne répond pas. Journaux du conteneur :"
    docker compose logs api
    exit 1
fi
ok "L'API répond sur /health."
info "Modèle $(json "$TMP/health.json" model) chargé depuis : $(json "$TMP/health.json" source_du_modele)"

etape "4. Démo : prédictions contrastées"
for f in examples/*.json; do
    curl -sf -X POST http://localhost:8000/predict \
        -H "Content-Type: application/json" --data-binary "@$f" -o "$TMP/pred.json" \
        || { echec "Prédiction impossible pour $f"; continue; }
    pred="$(json "$TMP/pred.json" prediction)"
    proba="$(json "$TMP/pred.json" probabilite)"
    if [ "$pred" = "oui" ]; then decision="souscrit"; else decision="ne souscrit pas"; fi
    printf '%-26s probabilité de souscription = %6.1f %%  -> %s\n' \
        "$(basename "$f" .json)" "$(awk "BEGIN{print $proba*100}")" "$decision"
done

etape "5. Rapport de dérive Evidently (dérive simulée sur balance)"
if ! curl -sf http://localhost:8000/drift-report -o "$TMP/drift.json"; then
    echec "Impossible d'obtenir le rapport de dérive."
    exit 1
fi
D="$TMP/drift.json"
REPORT_URL="http://localhost:8000$(json "$D" url)"
info "Features en dérive : $(json "$D" features_en_derive) sur $(json "$D" nombre_de_features)"
if [ "$(json "$D" derive_du_dataset)" = "true" ]; then
    global="oui"
else
    global="non (moins de 50 % des features dérivent)"
fi
info "Dérive du dataset détectée : $global"
ok "Rapport généré : $(json "$D" rapport)"

if [ $SKIP_TESTS -eq 0 ]; then
    etape "6. Tests automatiques"
    lancer "Exécution des tests pytest" docker compose run --rm dev pytest -q -p no:warnings
    ok "Tous les tests sont passés."
else
    info "Tests ignorés (--skip-tests)."
fi

etape "Terminé"
echo "API (Swagger)    : http://localhost:8000/docs"
echo "Interface MLflow : http://localhost:$MLFLOW_PORT"
echo "Rapport de dérive: $REPORT_URL"
echo "Pour tout arrêter : ./run_all.sh --stop"
