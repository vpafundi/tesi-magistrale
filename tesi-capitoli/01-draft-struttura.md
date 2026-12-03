# Draft — struttura generale

## Obiettivo della tesi (1 paragrafo)

Valutare se il classificatore di produzione basato su LLM (teacher) può essere distillato in un modello leggero (student) che ne riproduca le decisioni con qualità accettabile, e quale tipo di student convenga: uno Small Language Model fine-tunato (LoRA su Qwen3) oppure un modello classico (TF-IDF + regressione logistica) ottimizzato. Il confronto è condotto con un protocollo rigoroso: stesso split raggruppato per documento, stessa metrica (macro-F1 con bootstrap), configurazioni tracciate.

## Inquadramento: perché si parla di distillazione

- Distillazione intesa in senso ampio (*model compression*, Bucilă et al. 2006; Hinton et al. 2015): uno student addestrato a imitare un teacher su dati etichettati dal teacher. L'architettura dello student non è vincolata.
- Variante **black-box a etichette dure**: del teacher si conoscono solo le decisioni finali (niente probabilità o soft target), che sono le etichette silver del dataset.
- Da dichiarare: le etichette non sono state generate appositamente per la distillazione ma sono output storici di produzione; non c'è golden set, quindi tutte le metriche misurano l'accordo con il teacher, non l'accuratezza rispetto alla verità.

## Domande di ricerca

1. Uno student leggero può riprodurre le decisioni del classificatore LLM di produzione con qualità sufficiente per l'uso operativo?
2. Il fine-tuning di uno SLM porta vantaggi rispetto a una baseline lessicale ben ottimizzata, a parità di split e metrica?
3. Per quali macrocategorie la distillazione verso un modello classico è affidabile, e dove no?
4. Qual è il trade-off tra qualità, costo di addestramento/inferenza e complessità operativa?

## Filo narrativo

Costo del teacher in produzione → dati e pipeline di preparazione → EDA (segnale lessicale forte) → framework sperimentale → percorso a imbuto (baseline → SLM fine-tunato → TF-IDF ottimizzato) → risultati per macro → discussione (perché vince il modello semplice, limiti delle silver labels) → raccomandazione operativa.

## Indice capitoli (target)

| Cap. | Titolo | Contenuto | Stato |
|------|--------|-----------|-------|
| 1 | Introduzione | Contesto, costo del teacher, obiettivo, domande di ricerca, contributi | Da riscrivere |
| 2 | Background e stato dell'arte | Document classification, TF-IDF e modelli lineari, SLM, LoRA, knowledge distillation, silver labels | Da riscrivere |
| 3 | Dati e pipeline di preparazione | Estrazione, pulizia, anonimizzazione, tassonomia 4×19, corpus curated | Bozza outline |
| 4 | Analisi esplorativa | Distribuzioni, sbilanciamento, lunghezze, segnali lessicali, probe di separabilità | Parziale |
| 5 | Framework sperimentale | Experiment tracking, config/manifest/hash, split, prompt versionati, metriche, infrastruttura | Bozza outline |
| 6 | Esperimenti e risultati | Baseline → SLM fine-tunato (Qwen3-1.7B LoRA) → TF-IDF ottimizzato (Optuna), risultati per macro | Doc-med e doc-spesa pronti, denuncia e spesa medica in corso |
| 7 | Discussione | Perché vince TF-IDF, analisi errori, costi, limiti, minacce alla validità | Da fare |
| 8 | Conclusioni e sviluppi futuri | Raccomandazione operativa, sistema ibrido, encoder fine-tunati, golden set | Da fare |
| A | Appendici | Tassonomia, prompt, iperparametri e spazi di ricerca, dettagli pipeline | Da fare |

## Regole di confrontabilità

- Ogni confronto in tesi usa run con lo stesso `comparable_group` nel `manifest.json`.
- Famiglia di riferimento: `holdout_curated_v1` (corpus curated post-EDA). Le run `holdout_s42` sono su un altro dataset (`df_sample_all.parquet`): si citano solo come storia esplorativa, non nei confronti numerici.
- TF-IDF tuned usa CV su train+val e refit su train+val; lo SLM usa train con val per la selezione. Il test è comune e mai toccato: va scritto esplicitamente.

## TODO trasversali

- [ ] Riallineare i file in `capitoli/` alla nuova struttura (8 capitoli)
- [ ] Training su `denuncia` e `documento_di_spesa_medica` nella famiglia curated
- [ ] Verificare che la run TF-IDF di `documento_di_spesa` sia sullo split `holdout_curated_v1`
- [ ] Tabella costi: tempo di training, latenza e costo di inferenza per teacher, SLM e TF-IDF
- [ ] Figura: schema teacher → silver labels → student
- [ ] Bibliografia (distillation, model compression, SLM, LoRA, document classification)
- [ ] Allineare al template di ateneo
