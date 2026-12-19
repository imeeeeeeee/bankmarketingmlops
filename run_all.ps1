# Lance tout le projet de bout en bout (Docker uniquement).
# Utilisation (PowerShell, depuis le dossier du projet) :  .\run_all.ps1
#   -SkipTests : ne lance pas les tests pytest
#   -Stop      : arrête les conteneurs et quitte
param([switch]$SkipTests, [switch]$Stop)

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

function Etape($msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }
function Info($msg)  { Write-Host $msg -ForegroundColor Gray }
function Ok($msg)    { Write-Host "[OK] $msg" -ForegroundColor Green }
function Lancer($description, $cmd) {
    Write-Host "-> $description" -ForegroundColor Yellow
    Write-Host "   commande : $cmd" -ForegroundColor DarkGray
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ECHEC] $description (code $LASTEXITCODE)" -ForegroundColor Red
        exit 1
    }
}

if ($Stop) {
    Etape "Arrêt des conteneurs"
    Lancer "Arrêt de l'API et de MLflow" "docker compose --profile dev down"
    Ok "Tous les conteneurs sont arrêtés."
    exit 0
}

Etape "0. Vérification de Docker"
docker info *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ECHEC] Docker n'est pas démarré : lance Docker Desktop puis relance le script." -ForegroundColor Red
    exit 1
}
Ok "Docker est démarré."

Etape "1. Construction de l'image Docker de développement"
Lancer "Image de développement (DVC, MLflow, pytest)" "docker compose --profile dev build --quiet dev"
Ok "Image bank-marketing-dev prête."

Etape "2. Pipeline DVC : prepare -> train -> register -> drift"
if (-not (Test-Path "data/raw/bank_marketing.csv")) {
    Lancer "Récupération des données depuis le remote DVC" "docker compose run --rm dev dvc pull"
} else {
    Info "Données brutes déjà présentes (data/raw/bank_marketing.csv)."
}
Lancer "Exécution du pipeline (les étapes inchangées sont sautées)" "docker compose run --rm dev dvc repro"
Lancer "Vérification que tout est à jour (dvc status)" "docker compose run --rm dev dvc status"
Ok "Pipeline reproductible et à jour."

$s = Get-Content metrics/scores.json -Raw | ConvertFrom-Json
Info "Meilleur modèle : $($s.best_model)"
Info ("  ROC-AUC = {0:N3}   F1 = {1:N3}   précision = {2:N3}   rappel = {3:N3}   accuracy = {4:N3}" -f `
    $s.roc_auc, $s.f1, $s.precision, $s.recall, $s.accuracy)

Etape "3. Démarrage de l'API (port 8000) et de l'interface MLflow (port 5000)"
# L'image de l'API est construite APRÈS dvc repro : elle embarque le modèle exporté à jour
Lancer "Construction de l'image de l'API FastAPI" "docker compose build --quiet api"
Lancer "Démarrage de l'API" "docker compose up -d --force-recreate api"
Lancer "Démarrage de MLflow UI" "docker compose --profile dev up -d mlflow"

Write-Host "Attente de la réponse de l'API" -NoNewline
$pret = $false
for ($i = 0; $i -lt 60; $i++) {
    try { $h = Invoke-RestMethod http://localhost:8000/health -TimeoutSec 2; $pret = $true; break }
    catch { Write-Host "." -NoNewline; Start-Sleep -Seconds 2 }
}
Write-Host ""
if (-not $pret) {
    Write-Host "[ECHEC] L'API ne répond pas. Journaux du conteneur :" -ForegroundColor Red
    docker compose logs api
    exit 1
}
Ok "L'API répond sur /health."
Info "Modèle $($h.model) chargé depuis : $($h.source_du_modele)"

Etape "4. Démo : prédictions contrastées"
foreach ($f in Get-ChildItem examples/*.json) {
    $r = Invoke-RestMethod http://localhost:8000/predict -Method Post `
        -ContentType "application/json" -Body (Get-Content $f.FullName -Raw)
    $decision = if ($r.prediction -eq "oui") { "souscrit" } else { "ne souscrit pas" }
    "{0,-26} probabilité de souscription = {1,6:P1}  -> {2}" -f $f.BaseName, $r.probabilite, $decision
}

Etape "5. Rapport de dérive Evidently (dérive simulée sur balance)"
$d = Invoke-RestMethod http://localhost:8000/drift-report
$reportUrl = "http://localhost:8000$($d.url)"
Info "Features en dérive : $($d.features_en_derive) sur $($d.nombre_de_features)"
$global = if ($d.derive_du_dataset) { "oui" } else { "non (moins de 50 % des features dérivent)" }
Info "Dérive du dataset détectée : $global"
Ok "Rapport généré : $($d.rapport)"

if (-not $SkipTests) {
    Etape "6. Tests automatiques"
    Lancer "Exécution des tests pytest" "docker compose run --rm dev pytest -q -p no:warnings"
    Ok "Tous les tests sont passés."
} else {
    Info "Tests ignorés (-SkipTests)."
}

Etape "Terminé"
Write-Host "API (Swagger)    : http://localhost:8000/docs"
Write-Host "Interface MLflow : http://localhost:5000"
Write-Host "Rapport de dérive: $reportUrl"
Write-Host "Pour tout arrêter : .\run_all.ps1 -Stop"
