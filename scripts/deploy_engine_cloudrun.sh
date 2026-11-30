#!/usr/bin/env bash
# Deploys the engine to Google Cloud Run (free tier aware): a storage bucket, a service account,
# a generated API token in Secret Manager, a $5 budget alert, then the service itself.
#
# Run it in Google Cloud Shell (already logged in to gcloud):
#   git clone https://github.com/thedeepakreddy/DataScienceEngine.git
#   cd DataScienceEngine && bash scripts/deploy_engine_cloudrun.sh
#
# It is safe to run again: every step reuses what already exists. To redeploy after a code
# change: git pull && PROJECT_ID=<project> bash scripts/deploy_engine_cloudrun.sh
# The token never appears on screen; read it with
#   gcloud secrets versions access latest --secret=engine-token
# Every workspace is kept separate (ENGINE_REQUIRE_TENANT=1: callers name theirs in X-Engine-Tenant), with a
# storage quota each (ENGINE_TENANT_MAX_MB, default 1024). ENGINE_REQUIRE_TENANT=0 allows the shared space too.
# Optional: CORS_ORIGIN=https://your-app.example lets that web app upload straight to the bucket.
set -euo pipefail

REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-askdeepakai-engine}"
say() { printf '\n\033[1;36m▸ %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31m✗ %s\033[0m\n' "$*" >&2; exit 1; }

[ -f Dockerfile ] && [ -d engine ] || die "Run this from the repository root."

# ---------------------------------------------------------------- project
PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
if [ -z "$PROJECT_ID" ] || [ "$PROJECT_ID" = "(unset)" ]; then
  echo "Your projects:"; gcloud projects list --format="value(projectId)" | sed 's/^/  /'
  read -rp "Project ID to deploy into: " PROJECT_ID
fi
gcloud config set project "$PROJECT_ID" >/dev/null
BILLING=$(gcloud billing projects describe "$PROJECT_ID" --format="value(billingAccountName)" 2>/dev/null || true)
if [ -z "$BILLING" ]; then
  echo "$PROJECT_ID has no billing account linked. Cloud Run needs one even for the free tier."
  ACCOUNTS=$(gcloud billing accounts list --filter=open=true --format="value(name,displayName)" 2>/dev/null || true)
  [ -n "$ACCOUNTS" ] || die "You have no open billing account. Create one at https://console.cloud.google.com/billing, then rerun."
  echo "Your billing accounts:"; echo "$ACCOUNTS" | awk -F'\t' '{printf "  %d) %s  %s\n", NR, $1, $2}'
  read -rp "Link which one to $PROJECT_ID? Number: " PICK_BILLING
  ACCOUNT=$(echo "$ACCOUNTS" | awk -F'\t' -v n="$PICK_BILLING" 'NR==n {print $1}')
  [ -n "$ACCOUNT" ] || die "No account number $PICK_BILLING."
  gcloud billing projects link "$PROJECT_ID" --billing-account="${ACCOUNT#billingAccounts/}" >/dev/null
  BILLING="billingAccounts/${ACCOUNT#billingAccounts/}"
  echo "  linked ✓"
fi
say "Project $PROJECT_ID, region $REGION"

say "Enabling the APIs (first time takes a minute)"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com storage.googleapis.com \
  secretmanager.googleapis.com iam.googleapis.com billingbudgets.googleapis.com --quiet

# ---------------------------------------------------------------- budget alert
if [ -n "$BILLING" ] && ! gcloud billing budgets list --billing-account="${BILLING#billingAccounts/}" --format="value(displayName)" 2>/dev/null | grep -qx "askdeepakai-engine"; then
  say "Creating a \$5 budget alert (emails at 50%, 90%, 100%)"
  gcloud billing budgets create --billing-account="${BILLING#billingAccounts/}" --display-name="askdeepakai-engine" \
    --budget-amount=5USD --threshold-rule=percent=0.5 --threshold-rule=percent=0.9 --threshold-rule=percent=1.0 \
    --filter-projects="projects/$PROJECT_ID" >/dev/null || echo "  (Couldn't create the budget; add one in Console → Billing → Budgets & alerts.)"
fi

# ---------------------------------------------------------------- storage
BUCKET="gs://${PROJECT_ID}-engine"
if ! gcloud storage buckets describe "$BUCKET" >/dev/null 2>&1; then
  say "Creating the storage bucket $BUCKET"
  gcloud storage buckets create "$BUCKET" --location="$REGION" --uniform-bucket-level-access
fi
cat > /tmp/engine-lifecycle.json <<'EOF'
{"rule": [{"action": {"type": "Delete"}, "condition": {"age": 30, "matchesPrefix": ["engine/cache/", "engine/predlog/", "engine/uploads/"]}}]}
EOF
gcloud storage buckets update "$BUCKET" --lifecycle-file=/tmp/engine-lifecycle.json >/dev/null

# ---------------------------------------------------------------- service account
SA="askdeepakai-engine@${PROJECT_ID}.iam.gserviceaccount.com"
if ! gcloud iam service-accounts describe "$SA" >/dev/null 2>&1; then
  say "Creating the engine's service account"
  gcloud iam service-accounts create askdeepakai-engine --display-name="AskDeepakAI engine"
  sleep 10  # IAM is eventually consistent
fi
gcloud storage buckets add-iam-policy-binding "$BUCKET" --member="serviceAccount:$SA" --role=roles/storage.objectAdmin >/dev/null
gcloud iam service-accounts add-iam-policy-binding "$SA" --member="serviceAccount:$SA" --role=roles/iam.serviceAccountTokenCreator >/dev/null

# ---------------------------------------------------------------- token
if ! gcloud secrets describe engine-token >/dev/null 2>&1; then
  say "Generating the engine token in Secret Manager"
  openssl rand -hex 32 | tr -d '\n' | gcloud secrets create engine-token --data-file=- --replication-policy=automatic >/dev/null
fi
gcloud secrets add-iam-policy-binding engine-token --member="serviceAccount:$SA" --role=roles/secretmanager.secretAccessor >/dev/null
# Signs the short-lived, one-workspace keys given to notebook kernels and scripts.
if ! gcloud secrets describe engine-workspace-key >/dev/null 2>&1; then
  openssl rand -hex 32 | tr -d '\n' | gcloud secrets create engine-workspace-key --data-file=- --replication-policy=automatic >/dev/null
fi
gcloud secrets add-iam-policy-binding engine-workspace-key --member="serviceAccount:$SA" --role=roles/secretmanager.secretAccessor >/dev/null

# ---------------------------------------------------------------- deploy
say "Building and deploying the engine (Cloud Build; about 10–15 minutes the first time)"
gcloud config set builds/timeout 3600 >/dev/null
gcloud run deploy "$SERVICE" --source . --region "$REGION" --service-account "$SA" \
  --cpu 2 --memory 4Gi --min-instances 0 --max-instances 2 --concurrency 8 --timeout 3600 \
  --allow-unauthenticated --quiet \
  --set-env-vars "ENGINE_STORAGE=${BUCKET}/engine,ENGINE_LOG_FORMAT=json,ENGINE_SCHEDULER=0,ENGINE_REQUIRE_TENANT=${ENGINE_REQUIRE_TENANT:-1},ENGINE_TENANT_MAX_MB=${ENGINE_TENANT_MAX_MB:-1024}" \
  --set-secrets "ENGINE_TOKEN=engine-token:latest,ENGINE_WORKSPACE_KEY=engine-workspace-key:latest"
URL=$(gcloud run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')
TOKEN=$(gcloud secrets versions access latest --secret=engine-token)

say "Checking the engine at $URL"
curl -fsS "$URL/health" && echo
curl -fsS -H "X-Engine-Token: $TOKEN" "$URL/v2/info" | python3 -c "import sys,json;d=json.load(sys.stdin);print('  engine',d['engineVersion'],'·',d['capabilities'],'capabilities · storage',d['storage'])"
code=$(curl -s -o /dev/null -w '%{http_code}' "$URL/v2/info")
[ "$code" = "401" ] && echo "  without the token: 401 (protected) ✓" || die "The engine answered $code without a token; it should refuse."

# ---------------------------------------------------------------- CORS (optional)
if [ -n "${CORS_ORIGIN:-}" ]; then
  cat > /tmp/engine-cors.json <<EOF
[{"origin": ["$CORS_ORIGIN"], "method": ["PUT"], "responseHeader": ["Content-Type"], "maxAgeSeconds": 3600}]
EOF
  gcloud storage buckets update "$BUCKET" --cors-file=/tmp/engine-cors.json >/dev/null && echo "  bucket accepts direct uploads from $CORS_ORIGIN"
fi
unset TOKEN

say "Done"
echo "  Engine:  $URL"
echo "  Docs:    $URL/docs"
echo "  Token:   gcloud secrets versions access latest --secret=engine-token"
