# Come lanciare gli esperimenti (classic curated)

Guida operativa per la serie **`holdout_42_minimal`**: split master sul corpus curated, quattro macro con baseline + TF-IDF/BGE tuned.

Per contesto architetturale vedi [FRAMEWORK.md](FRAMEWORK.md); per MLflow/WIF [MLFLOW.md](MLFLOW.md); per Studio/tmux [SAGEMAKER_STEPS_1_2.md](SAGEMAKER_STEPS_1_2.md).

---

## 1. Ambiente

### Variabili d’ambiente (riferimento unico)

La CLI (`python -m slm_baseline.cli`) carica [`.env`](../.env.example) all’avvio con `override=false`: valori **già esportati** in shell/bashrc hanno precedenza. Path alternativo al file: `ENV_FILE=/path/.env`.

| Variabile | Obbligatoria | In `.env.example` | Ruolo |
|-----------|--------------|-------------------|--------|
| `REPO_ROOT` | No | (commento) | Sostituisce `${REPO_ROOT}` nel YAML; default = root del repo dal package |
| `DATA_DIR` | No* | (commento) | Base per `dataset.path` relativi; default `<repo>/data`. *Su Studio spesso = path assoluto del repo se il parquet non è sotto `data/` |
| `OUTPUT_DIR` | No | (commento) | Radice `outputs/`; default `<repo>/outputs`. Override CLI: `--output-root` |
| `S3_PREFIX` | Per sync | Sì | Prefisso S3 artefatti (`${S3_PREFIX}` in YAML → `experiments/<id>/`) |
| `DATA_S3_PREFIX` | Se dataset S3 | Sì | Base per `dataset.path` relativo con `dataset.source: s3` |
| `BGE_DEVICE` | Per BGE su GPU | Sì | `cuda` / `cpu` / `mps` |
| `PYTORCH_CUDA_ALLOC_CONF` | No | Sì | Es. `expandable_segments:True` (frammentazione VRAM) |
| `LOG_LEVEL` | No | No | `DEBUG`, `INFO`, … (logger pipeline) |
| `TRACKING_ENABLED` | No | No | `1` / `true` forza log MLflow anche con `tracking.enabled: false` nel YAML |
| `MLFLOW_TRACKING_URI` | Se tracking | Sì | Es. `databricks` |
| `MLFLOW_EXPERIMENT_NAME` | Se tracking | Sì | Path experiment su Databricks |
| `DATABRICKS_HOST` | WIF o PAT | Sì | URL workspace |
| `DATABRICKS_ACCOUNT_ID` | WIF | Sì | Account id |
| `DATABRICKS_CLIENT_ID` | WIF | Sì | Service principal |
| `AWS_WEB_IDENTITY_TOKEN_AUDIENCE` | WIF su SageMaker | Sì | Audience STS (vedi [MLFLOW.md](MLFLOW.md)) |
| `DATABRICKS_WIF_STS_DURATION` | No | No | Secondi token STS (default 3000) |
| `DATABRICKS_TOKEN` | PAT senza WIF | No | **Non** impostare insieme a WIF; con WIF lascia vuota (la CLI la valorizza). Dettagli in [MLFLOW.md](MLFLOW.md) |
| `HF_TOKEN` | Solo SLM/Gemma | No | Hub Hugging Face; non serve per la serie classic-only |
| `UV_HTTP_TIMEOUT` | No | No | Solo per `uv sync` (non letta dalla CLI Python) |

**Path senza `.env`:** se il repo ha `data/` e `outputs/` standard e lanci `uv run …` dalla root del progetto, **non serve** definire `REPO_ROOT`, `DATA_DIR`, `OUTPUT_DIR`.

### File `.env`

```bash
cp .env.example .env   # compila path assoluti Studio + S3/MLflow
```

Esempio path su SageMaker (decommenta in `.env` se il parquet è nella root del clone):

```bash
# REPO_ROOT=/home/sagemaker-user/tesi-magistrale
# DATA_DIR=/home/sagemaker-user/tesi-magistrale
# OUTPUT_DIR=/home/sagemaker-user/tesi-magistrale/outputs
```

### Python e dipendenze uv

**Usa Python 3.14**, non 3.15: `torch` (gruppo `classic-embed` / training) pubblica wheel solo per `cp314`. Su Studio, se `python --version` è 3.15, il repo include [`.python-version`](../.python-version) per `uv`:

```bash
uv python install 3.14
uv python pin 3.14
python --version   # deve essere 3.14.x

uv sync --group dev --group classic-embed --group tracking --group sagemaker
```

- **classic-embed**: BGE (`sentence-transformers`, `torch`)
- **tracking**: MLflow + Databricks WIF
- **sagemaker**: `s3fs` (sync + dataset S3)

---

## 2. Config YAML (tre livelli)

| File | Ruolo |
|------|--------|
| [`configs/base.yaml`](../configs/base.yaml) | Scheletro: path, split default, `dataset`, `sync`, `tracking` disabilitato |
| [`configs/experiments/holdout_42_minimal.yaml`](../configs/experiments/holdout_42_minimal.yaml) | **Solo prepare**: split sul parquet curated (`seed` 42, test 7%, val 5%) |
| `holdout_42_minimal__<macro>_tfidf_bge_tuned.yaml` | Esperimento **lanciabile**: scope macro, check ≥300 esempi/classe, 5 metodi classic, MLflow + `sync.auto` |

Macro attuali: `denuncia`, `documentazione_medica`, `documento_di_spesa`, `documento_di_spesa_medica`.

YAML storici: [`configs/experiments/archive/`](../configs/experiments/archive/).

### Dataset locale o S3

```yaml
dataset:
  source: local          # oppure s3
  path: curated/df_segments_curated_v1.parquet
  s3_prefix: ${DATA_S3_PREFIX}   # se s3 + path relativo
```

Con `source: s3`, il parquet viene scaricato in `DATA_DIR/.s3_cache/` e riusato alle run successive.

---

## 3. Sequenza di lancio (classic)

Tutti i comandi dalla root del repo:

```bash
# Opzionale se già in .env o layout data/outputs standard:
# export REPO_ROOT=$PWD DATA_DIR=$PWD OUTPUT_DIR=$PWD/outputs
```

### Step A — Master split (una volta)

```bash
uv run python -m slm_baseline.cli prepare \
  --config configs/experiments/holdout_42_minimal.yaml
```

Crea `outputs/experiments/holdout_42_minimal/` (`splits.parquet`, `manifest.json`). Verifica `splits_hash` se devi confrontarti con run SLM già esportate.

### Step B — Per ogni macro (prepare + classic)

Una macro alla volta su GPU (es. `ml.g5.4xlarge`), preferibilmente in **tmux**:

```bash
CFG=configs/experiments/holdout_42_minimal__denuncia_tfidf_bge_tuned.yaml

uv run python -m slm_baseline.cli prepare --config "$CFG"
uv run python -m slm_baseline.cli classic --config "$CFG"
```

**Prepare figlio**: eredita split dal master (`assignment_from: holdout_42_minimal`), applica scope macro, valida `data_checks.min_per_class: 300` (blocca se una `sub_category` è sotto soglia).

**Classic** esegue in ordine YAML:

1. `majority`, `random`, `tfidf_logreg`
2. `tfidf_logreg_tuned` (Optuna; cache TF-IDF poi cancellata se `cleanup_cache: true`)
3. `bge_m3_logreg_tuned` (encode pool+test, rilascio GPU, Optuna su LogReg; cache BGE poi cancellata)

Metodi con `metrics__<slug>.json` già presenti vengono **saltati** (resume). Optuna riprende da `optuna__<slug>.log` se interrotto. Per rifare tutto: `classic --rerun`.

### Step C — Confronto e sync

```bash
uv run python -m slm_baseline.cli compare
uv run python -m slm_baseline.cli sync --config "$CFG"   # se auto-sync fallito
```

Con `sync.auto: true`, a fine `classic` si tenta l’upload su `S3_PREFIX/experiments/<id>/` (senza `cache/`, `.npy`, `.npz`). Stato in `sync_status.json`; artefatti restano sempre in locale.

---

## 4. Cosa aspettarsi su disco

```
outputs/experiments/<experiment_id>/
  manifest.json
  splits.parquet
  runs/
    metrics__tfidf_logreg_tuned.json
    model__tfidf_logreg_tuned.joblib
    model__tfidf_logreg_tuned.json      # meta riproducibilità + model_s3_uri
    tuning__bge_m3_logreg_tuned.json
    ...
  sync_status.json                     # dopo classic se sync.auto
```

Modelli tuned: joblib in `runs/`; riferimento S3 nel meta JSON e tag MLflow (`model_s3_uri`, `best_*`, `embedding_revision` per BGE).

---

## 5. Ordine consigliato sulle 4 macro

1. `denuncia`
2. `documento_di_spesa_medica`
3. `documento_di_spesa` (può fallire prepare se <300 per classe)
4. `documentazione_medica` (TF-IDF pesante; BGE con `encode_batch_size` più basso nel YAML)

Se BGE va in OOM dopo un crash parziale: **non** cancellare `cache/bge` finché non hai metriche finali; abbassa solo `encode_batch_size` e rilancia `classic` (pool cache + resume Optuna).

---

## 6. Comandi utili

```bash
uv run python -m slm_baseline.cli tracking-smoke --config "$CFG"
uv run python -m slm_baseline.cli databricks-wif-check
uv run python -m slm_baseline.cli sync --all
```