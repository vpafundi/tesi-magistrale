# MLflow (Databricks nonprod)

Integrazione opzionale: **non cambia** `config_hash` (la chiave `tracking` è esclusa dall’hash).

## Dipendenze e credenziali

```bash
uv sync --group tracking   # mlflow + boto3 + databricks-sdk
```

### Locale (Mac) — PAT manuale

```bash
export DATABRICKS_HOST="https://<workspace>.cloud.databricks.com"
export DATABRICKS_TOKEN="dapi..."    # PAT nonprod — non in git
export MLFLOW_TRACKING_URI=databricks
export MLFLOW_EXPERIMENT_NAME="/path/al/tuo/experiment"
```

### SageMaker Studio — WIF (token short-lived)

Il tracker può ottenere un token **senza PAT** se sono impostate:

| Variabile | Ruolo |
|-----------|--------|
| `DATABRICKS_HOST` | URL workspace |
| `DATABRICKS_ACCOUNT_ID` | Account Databricks |
| `DATABRICKS_CLIENT_ID` | Service principal (OIDC) |
| `AWS_WEB_IDENTITY_TOKEN_AUDIENCE` | Audience per `sts:GetWebIdentityToken` (consigliato, es. `axa-it-dl-nonprod`) |
| `DATABRICKS_TOKEN_AUDIENCE` | Alternativa legacy = stessa audience STS; se usi `AWS_WEB_IDENTITY_TOKEN_AUDIENCE`, **non** impostarla (evita conflitti con OAuth SDK) |
| `DATABRICKS_WIF_STS_DURATION` | Opzionale (default `3000`, max 3600) |

Diagnostica STS senza MLflow:

```bash
uv run python -m slm_baseline.cli databricks-wif-check
```

Usa il ruolo AWS della sessione Studio (`boto3` default).

**Flusso auth MLflow (WIF):**

1. Se `DATABRICKS_TOKEN` è già valorizzato → MLflow lo usa (resta in env per tutta la sessione shell).
2. Se è vuoto e WIF è configurato → STS/OIDC, scrive il token in `DATABRICKS_TOKEN`.
3. Se la chiamata MLflow fallisce per auth (token scaduto) e WIF è configurato → nuovo token WIF + **un retry**.

Con solo PAT (Mac, senza WIF): devi aggiornare `DATABRICKS_TOKEN` a mano se scade; non c’è refresh automatico.

**Non** esportare un PAT in `DATABRICKS_TOKEN` insieme alle variabili WIF: il SDK Databricks rifiuta `oauth and pat`. Con WIF attivo, lascia `DATABRICKS_TOKEN` vuota (il bridge la imposta dopo lo scambio OIDC e **rimuove** `DATABRICKS_CLIENT_ID` / audience dall’env così MLflow usa solo host+token). Se avevi un PAT legacy in shell: `unset DATABRICKS_TOKEN` prima di `tracking-smoke`.

Stampa token per export manuale (stdout sensibile — non redirigere nei log job):

```bash
export DATABRICKS_TOKEN=$(uv run python -m slm_baseline.cli databricks-token)
```

### Abilitazione tracking

Override senza edit YAML: `export TRACKING_ENABLED=1`

## 1. Test connessione (senza dati)

```bash
export REPO_ROOT=$PWD DATA_DIR=$PWD/data OUTPUT_DIR=$PWD/outputs

uv run python -m slm_baseline.cli tracking-smoke \
  --config configs/experiments/mlflow_tracking.yaml
```

Output atteso: `mlflow run_id=...` e run visibile in Databricks.

## 2. Prepare + log configurazione su MLflow

Usa lo stesso YAML con `tracking.enabled: true` e path experiment impostato.

Per una run reale, **estendi** il tuo esperimento (non solo il template):

```yaml
# configs/experiments/holdout_curated_v1__denuncia_mlflow.yaml
extends: holdout_curated_v1__denuncia.yaml   # esempio

project_key: axa-doc-ai-segmentation
task: classification

tracking:
  enabled: true
  environment: nonprod
  mlflow:
    tracking_uri: ${MLFLOW_TRACKING_URI}
    experiment_name: ${MLFLOW_EXPERIMENT_NAME}
```

```bash
uv run python -m slm_baseline.cli prepare --config configs/experiments/<tuo>.yaml
```

MLflow crea:

- **Parent run** `prepare__<experiment_id>` con parametri manifest (`config_hash`, `splits_hash`, …) e artifact `manifest.json`, `config.resolved.yaml`, `run_config.json`
- File locale `outputs/experiments/<id>/.mlflow_parent_run_id` per run **child** classic

## 3. Classic + metriche su MLflow

```bash
uv run python -m slm_baseline.cli classic --config configs/experiments/<tuo>.yaml
```

Ogni slug (`tfidf_logreg_tuned`, …) → **nested run** con `accuracy`, `macro_f1`, model card (se `log_artifacts: true`).

Per metodi tuned con modello salvato: tag `model_s3_uri`, `model_local_path`, `embedding_revision` (BGE), `splits_hash`; parametri `best_*` da Optuna; artifact `model__<slug>.json` e `tuning__<slug>.json` (il joblib resta su S3 locale/sync).

## Campi YAML

| Campo | Ruolo |
|--------|--------|
| `project_key` | Progetto AXA (tag MLflow) |
| `task` | `classification`, futuro `extraction`, … |
| `tracking.enabled` | `false` in locale di default |
| `tracking.mlflow.experiment_name` | Path experiment Databricks; template default `/Shared/tesi/{project_key}/{task}` se vuoto |

## Note

- `tracking-smoke` usa un dataset campione nel template; per prepare reale usa YAML con parquet curated.
- Train / SLM: logging MLflow in roadmap; prepare + classic già coperti.
- Run lunghe (es. Optuna multi-ore): il token PAT/WIF può scadere **prima** del log classic su MLflow; con WIF il retry al log della slug classic rigenera il token (nessun refresh proattivo in background).