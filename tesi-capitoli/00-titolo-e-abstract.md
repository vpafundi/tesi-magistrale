# Titolo (bozza)

**Titolo provvisorio (IT):**  
Quando il modello più semplice basta: distillazione di un classificatore documentale assicurativo da LLM a TF-IDF

**Sottotitolo (opzionale):**  
Pipeline dati, framework sperimentale riproducibile e confronto con Small Language Models fine-tunati

**Titolo provvisorio (EN):**  
When the simplest model is enough: distilling an LLM-based insurance document classifier into TF-IDF

---

## Abstract (bozza — IT)

*(Da completare con i numeri definitivi di tutte e quattro le macro.)*

Nei flussi assicurativi automatizzati la classificazione dei documenti è affidata in produzione a una catena basata su modelli linguistici di grandi dimensioni: efficace, ma costosa in termini di inferenza, latenza e dipendenza da servizi esterni. Il lavoro indaga se sia possibile **distillare** questo classificatore in un modello più leggero, addestrato sulle sue stesse decisioni, mantenendo un livello di qualità compatibile con quello oggi accettato in produzione.

Il task è la predizione della microcategoria di un segmento OCR condizionata alla macrocategoria (4 macro, 19 micro). Le etichette di riferimento sono quelle prodotte dal sistema di produzione (*silver labels*): in assenza di un golden set annotato manualmente, le prestazioni misurano l'**accordo con il teacher**, cioè la capacità dello student di riprodurre il comportamento attualmente accettato.

Il contributo è sia ingegneristico sia sperimentale. Sono state sviluppate una pipeline di estrazione, pulizia e anonimizzazione dei dati, una pipeline di analisi esplorativa e un framework di experiment tracking che garantisce confronti allineati (stesso split raggruppato per documento, prompt versionati, metriche con intervalli di confidenza). Il percorso sperimentale parte da baseline semplici (random, majority, SLM zero-shot, TF-IDF + regressione logistica), prosegue con il fine-tuning LoRA di uno Small Language Model (Qwen3) e si conclude con un'ottimizzazione sistematica della baseline TF-IDF. Il risultato principale è che, sulle macro analizzate, il modello lessicale ottimizzato supera lo SLM fine-tunato a costi di addestramento e inferenza nettamente inferiori, con prestazioni elevate su documentazione medica e documenti di spesa.

**Parole chiave:** knowledge distillation, classificazione testuale, TF-IDF, small language models, LoRA, documenti assicurativi, OCR, silver labels, MLOps.

---

## Abstract (bozza — EN)

*(Placeholder — mirror of Italian abstract once finalized.)*

---

## Metadati tesi

| Campo | Valore |
|--------|--------|
| Studente | Vincenzo Pafundi |
| Anno accademico | 2025–2026 |
| Relatore | *(da compilare)* |
| Correlatore | *(da compilare)* |
| Ateneo / corso | *(da compilare)* |
