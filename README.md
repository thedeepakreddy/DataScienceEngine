# Data Science Engine

[![CI](https://github.com/thedeepakreddy/DataScienceEngine/actions/workflows/ci.yml/badge.svg)](https://github.com/thedeepakreddy/DataScienceEngine/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![License: BUSL-1.1](https://img.shields.io/badge/license-BUSL--1.1-blue)

> A complete, self-hosted **data science and machine learning engine** behind one HTTP API.
> Upload a dataset, then ask for a statistical test, a causal estimate, an AutoML model, a
> forecast, customer segments, a text analysis or a drift report. You get back **real numbers
> computed by tested libraries**, with a reproducibility record attached to every result.

This is the engine that powers [**Data Science Studio**](https://github.com/thedeepakreddy/DataScienceStudio),
packaged on its own so any project can use it: a web app, a notebook, a script, a backend
service or an AI agent.

---

## Contents

- [At a glance](#at-a-glance)
- [Why it exists](#why-it-exists)
- [What it can do](#what-it-can-do)
- [Quick start (5 minutes)](#quick-start-5-minutes)
- [How it works](#how-it-works)
- [Workspace catalog](#workspace-catalog-one-shared-record-of-a-project)
- [Multi-tenant workspaces](#multi-tenant-workspaces)
- [Using it from your own project](#using-it-from-your-own-project)
- [The API](#the-api)
- [Trust: how results are checked](#trust-how-results-are-checked)
- [Configuration](#configuration)
- [Deploy](#deploy)
- [Project structure](#project-structure)
- [Development](#development)
- [Known limits](#known-limits)
- [Further reading](#further-reading)

---

## At a glance

| | |
|---|---|
| **What** | A Python service (FastAPI) with **66 analyses** across **13 areas**: statistics, Bayesian, survival, causal inference, experiments, machine learning, MLOps, time series, unsupervised learning, text and NLP, optimisation, data quality and data connectors. |
| **How you use it** | Plain HTTP and JSON: `POST /v2/run/{analysis}` with a dataset ID and parameters. Interactive docs at `/docs`. |
| **Machine learning** | AutoML over 12+ model families (linear, elastic net, k-NN, SVM, naive Bayes, random forest, extra trees, histogram gradient boosting, **XGBoost**, **LightGBM**, **CatBoost**, neural net), tuned by **Optuna** on a time budget, with a stacked ensemble, SHAP explanations, conformal prediction intervals, fairness checks and a model registry. |
| **Big data** | Datasets are stored once as Parquet and queried with **DuckDB**, so they don't have to fit in memory. Tested on 5 million rows. |
| **Reproducible** | Every result carries a manifest: engine and library versions, data fingerprint, parameters, seed and timings. Any run can be exported as a methods section or a Jupyter notebook that re-checks it. |
| **Multi-tenant** | Every user or company gets a fully separate workspace (`X-Engine-Tenant`): datasets, models, runs, jobs, schedules and audit log are stored apart, with quotas, one-call erase and automatic expiry of anonymous workspaces. |
| **Production ready** | Token auth, background jobs with progress and cancel, result cache, audit log, structured logs, schedules, typed errors, Docker image, one-command deploy to Google Cloud Run (free tier) or Hugging Face Spaces. |
| **Tested** | 222 tests, including checks against published reference results (R, SciPy, statsmodels, lifelines). |

---

## Why it exists

Many data tools, especially ones with an AI assistant, let a language model *describe* an
analysis and quietly make up the numbers. This engine takes the opposite approach:

- **Numbers come from real code only.** Every metric, p-value, interval, forecast and
  importance score is computed by scikit-learn, statsmodels, SciPy, lifelines, XGBoost and
  the like, or by the engine's own tested code, on your actual data.
- **Results can be checked.** Each result says exactly which method, which library version,
  which data (by SHA-256 fingerprint) and which seed produced it. Run it again and you get
  the same answer.
- **One engine, many projects.** Because it is a stateless HTTP service, the same engine can
  sit behind a dashboard, a notebook, a chatbot or a batch job without being rewritten.

---

## What it can do

Each analysis below is one call: `POST /v2/run/<name>`. Every parameter is listed in
[docs/ENGINE_CAPABILITIES.md](docs/ENGINE_CAPABILITIES.md), which is generated from the code.

| Area | Analyses |
|---|---|
| **Data connectors** (6) | Files (CSV, Excel, JSON, Parquet), web addresses, REST APIs, PostgreSQL and MySQL, BigQuery, Google Cloud Storage, Tableau and Power BI workbooks |
| **Data quality and prep** (7) | Profiling, validation rules, outliers (IQR, Isolation Forest), PII detection and masking, sample-based estimates with error bounds, preparation recipes (join, union, pivot, window, group, filter, dedupe, impute, encode, scale, bin, date parts, SQL) |
| **Statistics** (11) | Auto-chosen two-variable comparison, ANOVA/ANCOVA, GLMs (Poisson, negative binomial, gamma, binomial), mixed-effects models, robust and quantile regression, bootstrap CIs, nonparametric tests, normality tests, correlation matrix with p-values, multiple-testing correction, power and sample size |
| **Bayesian** (3) | Bayesian A/B test, Bayesian linear regression, Bayes-factor t-test |
| **Survival** (2) | Kaplan–Meier curves with log-rank tests, Cox and AFT regression |
| **Causal inference** (6) | Propensity matching and weighting, difference-in-differences, synthetic control, instrumental variables (2SLS), regression discontinuity, uplift modelling |
| **Experiments** (5) | A/B tests with CUPED, sample size, sequential test boundaries, sample-ratio-mismatch check, multi-armed bandits |
| **Machine learning** (5) | AutoML (train, tune and compare models), explanations (SHAP, partial dependence, surrogate tree), fairness audit, feature selection, batch scoring |
| **MLOps** (2 + registry) | Drift and performance monitoring, retrain-on-drift; plus a model registry with versions and stages, model cards, online prediction with reason codes, schedules and an audit log |
| **Time series** (5) | Forecasting (naive, ETS, auto-ARIMA/SARIMA, Theta, LightGBM lags, ensemble) with rolling backtests and calibrated intervals, hierarchical forecasts, decomposition, anomalies, change points |
| **Unsupervised** (3) | Clustering (k-means, GMM, HDBSCAN, Ward, DBSCAN) with cluster profiles, PCA/UMAP/t-SNE maps, market-basket rules |
| **Text and NLP** (8) | Keywords, sentiment and topics; pretrained transformers (MiniLM embeddings, RoBERTa sentiment, DeBERTa zero-shot labels, BERT named entities) run on CPU with ONNX Runtime; semantic search and duplicate finding |
| **Optimisation** (3) | Linear and integer programming with shadow prices, Monte Carlo simulation, what-if scenarios through a trained model |

---

## Quick start (5 minutes)

**Requirements:** Python 3.13 (or Docker).

```bash
git clone https://github.com/thedeepakreddy/DataScienceEngine.git
cd DataScienceEngine
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --port 8000
```

Open <http://localhost:8000/docs> for interactive API docs. (Locally the engine is open. Once you
set `ENGINE_TOKEN`, every route except `/` and `/health` needs it in the `X-Engine-Token`
header, `/docs` included. The examples below send it either way.) Then try it from a second terminal:

```bash
TOKEN="X-Engine-Token: change-me"

# 1. Upload a dataset (CSV, Excel, JSON or Parquet). It's stored as Parquet and gets an ID.
curl -H "$TOKEN" -F file=@churn.csv -F name=churn http://localhost:8000/v2/datasets/upload
#  → {"id": "ds_8bfbd76f…", "rows": 400, "columns": [{"name": "tenure", "type": "integer"}, …]}

# 2. Run a statistical test. The engine picks the right one and checks its assumptions.
curl -H "$TOKEN" -H "Content-Type: application/json" \
  -d '{"dataset_id": "ds_8bfbd76f…", "params": {"a": "tenure", "b": "churned"}}' \
  http://localhost:8000/v2/run/stats.compare
#  → {"status": "done", "result": {"meanDifference": 3.28, "ciBootstrap": [-2.76, 9.11],
#      "effect": {"cohen_d": 0.15, …}, "assumptions": {…}, "manifest": {…}}, "runId": "run_…"}

# 3. Train a model with AutoML. Long tasks run as background jobs.
curl -H "$TOKEN" -H "Content-Type: application/json" \
  -d '{"dataset_id": "ds_8bfbd76f…", "params": {"target": "churned", "time_budget_s": 30, "name": "churn-model"}}' \
  http://localhost:8000/v2/run/ml.automl
#  → {"status": "queued", "job": {"id": "job_5570…", "progress": 0.0}, "runId": "run_…"}

curl -H "$TOKEN" http://localhost:8000/v2/jobs/job_5570…          # progress, then "done"
curl -H "$TOKEN" http://localhost:8000/v2/jobs/job_5570…/result   # leaderboard, champion, metrics, ROC, SHAP…

# 4. Use the registered model.
curl -H "$TOKEN" -H "Content-Type: application/json" \
  -d '{"rows": [{"tenure": 3, "monthly_charges": 95.5, "contract": "monthly"}]}' \
  http://localhost:8000/v2/models/churn-model/predict
#  → {"predictions": [{"prediction": "0", "probability_1": 0.37, "prediction_set": ["0", "1"]}], …}
```

These outputs are shortened from a real run on a 400-row sample.

**With Docker** (includes the pretrained text models, so it's a large image):

```bash
docker build -t ds-engine .
docker run -p 8000:8000 -e ENGINE_TOKEN=change-me ds-engine
```

---

## How it works

```
                  ┌───────────────────────────── engine (FastAPI, one process) ─────────────────────────────┐
your app ──HTTP──▶│ token check → audit log → /v2 router                                                     │
 (web, notebook,  │                              │                                                           │
  agent, script)  │      datasets ◀──────────────┼──────────▶ registry of 66 typed capabilities              │
                  │  (Parquet + DuckDB,          │            stats · bayes · survival · causal · exp · ml    │
                  │   content fingerprints)      │            mlops · ts · unsup · text · opt · data · connect│
                  │                              ▼                                                           │
                  │                     run now (sync) or as a job (worker pool, progress, cancel)           │
                  │                              │                                                           │
                  │                     result + manifest ──▶ cache · run history · model registry           │
                  └──────────────────────────────┼───────────────────────────────────────────────────────────┘
                                                 ▼
                              storage: local folder (dev) or Google Cloud Storage (prod)
```

1. **Datasets.** An upload is converted to Parquet once and identified by the SHA-256 of its
   contents, so the same data always has the same ID. Analyses read it through DuckDB.
2. **Capabilities.** Every analysis is a registered Python function with a typed parameter
   model (Pydantic). Bad parameters are rejected with a message naming the field, before
   any work starts.
3. **Sync or job.** Quick analyses answer straight away. Heavy ones (AutoML, forecasting,
   clustering…) become background jobs with progress messages and a cancel switch. Pick
   with `"mode": "sync" | "job" | "auto"`.
4. **Results.** Each result includes a `manifest` (versions, fingerprint, parameters, seed,
   timings). Identical requests are answered from the cache. Every run is recorded, can be
   grouped into experiments and compared, and can be exported as a methods paragraph or a
   Jupyter notebook.
5. **Models.** Models trained by AutoML go into a registry with versions, stages
   (staging, production, archived), model cards, online and batch prediction, and drift
   monitoring that can trigger retraining.

---

## Workspace catalog: one shared record of a project

Several screens (a web app, notebooks, agents) can work on the same data without overwriting each other:

- **Named datasets with immutable versions:** `POST /v2/catalog/datasets/{name}/versions` adds a version (an engine dataset id, a label, where it came from, the operation and its code). Names work as SQL tables and Python or R variables.
- **No silent overwrites:** each write states the version it was based on (`base`); if the head moved, it is refused with `409 version_conflict` unless `force` is set (and logged).
- **Undo:** `POST /v2/catalog/datasets/{name}/head` moves the current version.
- **How each version was made:** a version can record its operation, its code (`code`, `code_language`: SQL, Python or R) and the other tables it was made from (`inputs`, its lineage). `GET /v2/catalog/datasets/{name}/history?from=&to=` returns what changed between two versions along the versions' parents, including anything undone on the way.
- **Projects:** `GET/PUT /v2/projects/{name}` keeps an app's work around a table (pinned results, dashboards, analysis history) as one revision-checked document, so it follows the table to other devices and teammates; saves are announced on the activity log (`project.saved`).
- **Lineage:** `GET /v2/catalog/lineage` lists what each table was made from and what is out of date (tables whose inputs moved on, directly or further up; models trained on an older version; notebook cells that read one), with the order to update them in. `POST /v2/catalog/datasets/{name}/refresh` makes a SQL-made table again from the latest versions of its inputs.
- **Activity log and live updates:** `GET /v2/catalog/changes?after=<seq>&wait=<s>` returns everything after a point (new versions, head moves, finished analyses) and can wait for the next change.
- **Safe with several engine instances:** the record is updated with compare-and-swap (Cloud Storage generation checks).

**Notebook SQL:** `POST /v2/catalog/query` runs one read-only DuckDB query where every named dataset is a table (at its current version, or pinned with `versions`), reports which versions it read, and with `save_as` saves the full result as a new version recorded as made in a notebook, with its SQL. Notebooks are stored per workspace in Jupyter format with revision checks: `GET/POST /v2/notebooks`, `GET/PUT/DELETE /v2/notebooks/{id}`; each says its language (`sql`, `python` or `r`, from its kernel).

`GET /v2/catalog` lists every dataset and version; `GET /v2/catalog/datasets/{name}?version=N` gives one version's full record. Covered by `tests/test_v2_catalog.py`.

---

## Multi-tenant workspaces

One engine can safely serve many users or many companies. The caller (normally your
app's backend, which holds the engine token) names the workspace in a header:

```bash
curl -H "X-Engine-Token: …" -H "X-Engine-Tenant: org-acme" http://localhost:8000/v2/datasets
```

- Everything a workspace creates (datasets, models, runs, jobs, cached results,
  schedules and its audit log) is stored under its own prefix. Another workspace
  can't list, read, use, change or delete it. Background jobs and scheduled runs
  carry their workspace with them.
- `ENGINE_REQUIRE_TENANT=1` refuses `/v2` requests that don't name a workspace
  (the deploy scripts set it). Without it, such requests use a shared default space.
- `GET /v2/tenant` shows what a workspace holds and its quota; `DELETE /v2/tenant`
  erases all of it (for "delete my data" requests).
- `ENGINE_TENANT_MAX_MB` sets a storage quota per workspace. Workspaces whose id
  starts with `anon-` are erased after `ENGINE_ANON_TTL_DAYS` (default 30) without use.
- Ids are 3–64 letters, digits, `-` or `_`. Use opaque ids (for example a keyed hash
  of the user or company), not email addresses.
- From the engine's own Cloud Storage bucket, a workspace can only import files it uploaded itself.
- **Workspace keys** let code you don't fully trust (a notebook kernel, a script) use one
  workspace without the engine token. With `ENGINE_WORKSPACE_KEY` set (32+ characters), the
  engine accepts `X-Workspace-Token: <key>`, an expiring key for one workspace signed with it
  (`engine.tenancy.mint_workspace_token`). Such a key reaches that workspace's `/v2` routes
  only: never another workspace, never erasing it, never ticking schedules.
  `GET /v2/catalog/datasets/{name}/data?format=parquet|csv` gives a notebook a whole table.

The isolation is covered by `tests/test_v2_tenancy.py` and `tests/test_v2_workspace_keys.py`. Data Science Studio uses this:
its server derives each visitor's workspace from a signed session or a single sign-on login.

---

## Using it from your own project

The engine is just HTTP, so any language works. Two helpers are included:

**Python** (with `requests`):

```python
import requests

ENGINE = "http://localhost:8000"
H = {"X-Engine-Token": "change-me"}

ds = requests.post(f"{ENGINE}/v2/datasets/upload", headers=H,
                   files={"file": open("sales.csv", "rb")}, data={"name": "sales"}).json()

r = requests.post(f"{ENGINE}/v2/run/ts.forecast", headers=H, json={
    "dataset_id": ds["id"],
    "params": {"date": "month", "value": "sales", "horizon": 12},
    "mode": "sync",                      # wait for the answer in this request
}).json()

print(r["result"]["manifest"])           # how the number was made
```

**TypeScript:** [`clients/typescript/contract.generated.ts`](clients/typescript/contract.generated.ts)
holds a type for every capability's parameters, the capability catalogue and the list of
routes, generated from the engine itself. Copy it into a front end and calls like
`run<'ts.forecast'>(params)` are type-checked. A wrong parameter is a compile error.

**Good practice:** keep `ENGINE_TOKEN` on your server. Browsers should call your backend,
which adds the token and forwards the request to the engine.

---

## The API

Full, interactive reference: `GET /docs` (Swagger) or `GET /openapi.json` on a running engine (send the token if one is set).

| Group | Routes |
|---|---|
| Info | `GET /health` (open) · `GET /v2/info` · `GET /v2/capabilities` · `GET /v2/text-models` |
| Datasets | `POST /v2/datasets/upload` · `POST /v2/datasets` (from JSON rows) · `POST /v2/datasets/upload-url` (signed URL for big files) · `GET /v2/datasets` · `GET /v2/datasets/{id}` · `GET /v2/datasets/{id}/preview` · `POST /v2/datasets/{id}/query` (read-only SQL) · `DELETE /v2/datasets/{id}` · `POST /v2/files/upload` |
| Run analyses | `POST /v2/run/{name}` |
| Jobs | `GET /v2/jobs` · `GET /v2/jobs/{id}` · `GET /v2/jobs/{id}/result` · `POST /v2/jobs/{id}/cancel` |
| Models | `GET /v2/models` · `GET /v2/models/{ref}` · `PATCH` / `DELETE /v2/models/{id}` · `POST /v2/models/{ref}/predict` · `GET /v2/models/{ref}/card` · `GET /v2/models/{ref}/monitoring` · `GET /v2/models/{ref}/download` |
| Runs and experiments | `GET /v2/runs` · `GET /v2/runs/{id}` · `POST /v2/runs/compare` · `GET /v2/experiments` · `GET /v2/runs/{id}/methods` · `GET /v2/runs/{id}/notebook` |
| Automation | `POST /v2/pipelines/run` · `POST`/`GET`/`PATCH`/`DELETE /v2/schedules` · `POST /v2/schedules/tick` |
| Workspace | `GET /v2/tenant` · `DELETE /v2/tenant` (erase everything) |
| Notebooks | `POST /v2/catalog/query` · `GET`/`POST /v2/notebooks` · `GET`/`PUT`/`DELETE /v2/notebooks/{id}` |
| Catalog | `GET /v2/catalog` · `GET /v2/catalog/datasets/{name}` · `GET …/{name}/data` · `GET …/{name}/history` · `GET /v2/catalog/lineage` · `POST …/{name}/refresh` · `GET`/`PUT /v2/projects/{name}` · `POST …/{name}/versions` · `POST …/{name}/head` · `GET /v2/catalog/changes` |
| Governance | `GET /v2/audit` |

`{ref}` is a model ID, a name (latest version), `name@v3`, `name@staging` or `name@production`.

**Errors** always look like `{"detail": "a readable message", "code": "invalid_params"}`, with
the matching HTTP status: 400 bad data, 401 missing token, 404 not found, 413 too large,
422 invalid parameters, 503 a model or service is unavailable.

The original v1 endpoints (`/train`, `/predict`, `/eda`, `/forecast`, `/hypothesis-test`,
`/stats/*`, `/monitor/drift`, …) are still served for older clients.

---

## Trust: how results are checked

The test suite (`tests/`, 222 tests) checks results three ways:

- **Planted effects:** the test hides a known signal in synthetic data, and the engine must
  find it (a real treatment effect, a real change point, a real cluster).
- **Library cross-checks:** answers are compared with SciPy and statsmodels.
- **Published references:** R's Dobson Poisson GLM; Kaplan–Meier, log-rank and Cox on the
  Gehan leukaemia data; the JZS Bayes factor; O'Brien–Fleming boundaries; a textbook linear
  program with its shadow prices; the published sentence-transformers similarity.

**Benchmark** (4 vCPU, 5,000,000 rows, a 265 MB CSV): ingest to Parquet in 1.0 s (26 MB on
disk), profile every column in 3.5 s, SQL group-by with a 90th percentile in 0.1 s, peak
memory about 1 GB. Details in [docs/ENGINE_PLAN.md](docs/ENGINE_PLAN.md).

Design choices worth knowing:

- Imbalanced classes use class weights and thresholds tuned on out-of-fold predictions,
  not SMOTE, which distorts probabilities.
- Prediction intervals and sets are **conformal**, so their coverage is guaranteed.
- The pretrained text models are pinned to exact Hugging Face commits and run offline in
  the Docker image, so text results are reproducible too.

---

## Configuration

All settings are environment variables. None are required for local use.

| Variable | Default | What it does |
|---|---|---|
| `ENGINE_TOKEN` | unset (open) | Shared secret. Every request except `/` and `/health` must send it as `X-Engine-Token`. **Set it anywhere public.** |
| `ENGINE_STORAGE` | a temp folder | A local folder, or `gs://bucket/prefix` for Google Cloud Storage. |
| `ENGINE_MAX_UPLOAD_MB` | 2048 | Largest upload accepted. |
| `ENGINE_JOB_WORKERS` | 2 | Background jobs run at once. |
| `ENGINE_SCHEDULER` | 1 | In-process schedule checks every 30 s (set 0 on serverless hosts). |
| `ENGINE_LOG_FORMAT` / `ENGINE_LOG_LEVEL` | text / INFO | `json` gives structured logs. |
| `ENGINE_REQUIRE_APPROVAL` | 0 | 1 = promoting a model to production needs an approver. |
| `ENGINE_MODEL_DIR` | `~/.cache/data-science-engine-models` | Where the pretrained text models live. |
| `ENGINE_ALLOW_PRIVATE_NETWORK` | 0 | 1 = connectors may reach private addresses (local development only). |
| `ENGINE_REQUIRE_TENANT` | 0 | 1 = every `/v2` request must name its workspace (`X-Engine-Tenant`). |
| `ENGINE_TENANT_MAX_MB` | none | Storage quota per workspace. |
| `ENGINE_ANON_TTL_DAYS` | 30 | Idle `anon-…` workspaces are erased after this many days (0 = never). |
| `ENGINE_WORKSPACE_KEY` | unset (off) | 32+ characters: signs the one-workspace keys accepted in `X-Workspace-Token`. |

The full list is in [docs/DEPLOY_ENGINE.md](docs/DEPLOY_ENGINE.md#engine-settings).

---

## Deploy

| Where | Cost | How |
|---|---|---|
| **Google Cloud Run** | Fits the free allowance for light use | In Cloud Shell: `bash scripts/deploy_engine_cloudrun.sh`. It creates the bucket, service account, token (Secret Manager) and a $5 budget alert, then builds and deploys. Safe to rerun. |
| **Hugging Face Spaces** | Free, no card (2 vCPU, 16 GB) | `HF_TOKEN=<write token> python scripts/deploy_engine_hf.py` |
| **Anywhere with Docker** | Your host | `docker build -t ds-engine . && docker run -p 8000:8000 -e ENGINE_TOKEN=… ds-engine` |

Step-by-step guide, costs and security notes: [docs/DEPLOY_ENGINE.md](docs/DEPLOY_ENGINE.md).

---

## Project structure

```
.
├── main.py                  FastAPI app: v1 endpoints + mounts the v2 engine
├── engine/                  The v2 engine
│   ├── api.py               /v2 routes: datasets, run, jobs, workspace; tenant, token and audit middleware
│   ├── tenancy.py           Workspaces: per-tenant storage, quotas, retention
│   ├── mlops_api.py         /v2 routes: models, runs, experiments, pipelines, schedules, audit
│   ├── registry.py          Capability registry (name → typed params → function)
│   ├── core.py              Errors, manifests, the run context
│   ├── datasets.py          Parquet storage, fingerprints, DuckDB queries
│   ├── jobs.py              Background worker pool, progress, cancel, result cache
│   ├── storage.py           Local disk or Google Cloud Storage
│   ├── models.py            Model registry, versions, stages, cards
│   ├── tracking.py          Run history and experiments
│   ├── reports.py           Methods-section writer, notebook export
│   ├── ml_core.py           AutoML internals: model zoo, Optuna search, CV, metrics, conformal
│   ├── text_models.py       Pinned ONNX transformer models
│   └── capabilities/        One module per area (stats_tests, stats_models, bayes_survival,
│                            causal, experiments, ml, mlops, timeseries, unsupervised,
│                            text_models, text_optimize, data_profile, data_quality,
│                            data_prep, data_connectors, bi_import)
├── stats_engine.py, model_extras.py, forecasting.py, monitoring.py    v1 helpers
├── tests/                   197 pytest tests
├── clients/typescript/      Generated TypeScript contract (types for every capability)
├── scripts/                 gen_contract.py, deploy_engine_cloudrun.sh, deploy_engine_hf.py
├── docs/                    Capability catalogue, deploy guide, design plan
├── Dockerfile               Production image (Python 3.13, text models baked in)
├── requirements.in          What the code imports
└── requirements.txt         Pinned lockfile used by the image, CI and tests
```

---

## Development

```bash
pip install -r requirements-dev.txt
python -m engine.text_models --download     # once, about 530 MB, for the text-model tests
ruff check .
ENGINE_SCHEDULER=0 pytest tests -q
```

**Adding an analysis:** write a function in the right `engine/capabilities/*.py` module,
give it a Pydantic parameter model and register it. Then regenerate the catalogue and the
TypeScript contract:

```bash
python scripts/gen_contract.py              # CI checks this with --check
```

**Updating dependencies:** edit `requirements.in`, rebuild the lockfile and run the tests
(see [docs/DEPLOY_ENGINE.md](docs/DEPLOY_ENGINE.md#updating-dependencies)).

---

## Known limits

- The PostgreSQL, MySQL, BigQuery and Cloud Storage connectors and the signed upload URL
  need real cloud credentials, so tests cover only their safety checks.
- Running jobs live in the engine's process, so it runs one Uvicorn worker per instance.
  Scale out with more instances, not more workers.
- On Cloud Run, CPU is throttled outside requests. Use `"mode": "sync"` for heavy work, or
  deploy with `--no-cpu-throttling`.
- Models are saved with joblib, which can run code when loaded. The engine only loads
  models it trained itself and has no endpoint to upload one. Keep it that way.

---

## Further reading

- [docs/ENGINE_CAPABILITIES.md](docs/ENGINE_CAPABILITIES.md): every analysis and every parameter (generated)
- [docs/DEPLOY_ENGINE.md](docs/DEPLOY_ENGINE.md): deployment, costs, settings and security
- [docs/ENGINE_PLAN.md](docs/ENGINE_PLAN.md): design record, comparison with commercial platforms, benchmarks
- [Data Science Studio](https://github.com/thedeepakreddy/DataScienceStudio): the full studio and AI agent team built on this engine

## License

The engine is **source available** under the [Business Source License 1.1](LICENSE) (BUSL-1.1), © 2026 Gorisi Deepak Reddy.

- **You may** read, copy, modify and redistribute it, use it for learning, testing and development, and use it in production, including inside your own products and for your own organisation.
- **You may not** offer it (or a modified version, or a product whose main value is its functionality) to others as a hosted, managed or embedded data science, analytics or machine-learning service without a commercial license. Ask at support@datasciencestudio.run.place.
- **It becomes open source:** each version switches to the GNU Affero General Public License v3.0 four years after it is published.
- Versions published before 29 November 2026 were released under the MIT License and stay under it.
