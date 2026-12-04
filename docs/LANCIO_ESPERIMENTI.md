# Come lanciare gli esperimenti (classic curated)

Guida operativa per la serie **`holdout_42_minimal`**: split master sul corpus curated, quattro macro con baseline + TF-IDF/BGE tuned.

Per contesto architetturale vedi [FRAMEWORK.md](FRAMEWORK.md); per MLflow/WIF [MLFLOW.md](MLFLOW.md); per Studio/tmux [SAGEMAKER_STEPS_1_2.md](SAGEMAKER_STEPS_1_2.md).

---

## 1. Ambiente

### Variabili

| Variabile | Ruolo |
|-----------|--------|
| `REPO_ROOT` | Root del repository (opzionale: calcolata dal package) |
| `DATA_DIR` | Base path dataset in locale (`dataset.path` relativi) |
| `OUTPUT_DIR` | `outputs/experiments/<id>/` |
| `S3_PREFIX` | Upload artefatti (`sync` / `sync.auto` nel YAML) |
| `DATA_S3_PREFIX` | Base S3 se `dataset.source: s3` con path relativo |
| `BGE_DEVICE` | `cuda` / `cpu` per encode BGE |
| `TRACKING_ENABLED` | `1` forza MLflow anche se `tracking.enabled: false` nel YAML |
| `LOG_LEVEL` | `INFO`, `DEBUG`, … |

### File `.env`

```bash
cp .env.example .env   # compila una volta per macchina
```

La CLI carica `.env` all’avvio (`override=false`: valori già in shell/bashrc vincono). Path alternativo: `ENV_FILE=/path/.env`.

### Dipendenze uv

```bash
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
export REPO_ROOT=$PWD DATA_DIR=$PWD OUTPUT_DIR=$PWD/outputs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# + BGE_DEVICE=cuda, S3_PREFIX, MLflow/Databricks se serve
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