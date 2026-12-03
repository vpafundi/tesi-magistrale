# Capitolo 1 — Introduzione

**Stato:** seconda stesura (con fonti)  
**Estensione target:** ~7–9 pagine

> Convenzioni: `[DA COMPLETARE: …]` indica un dato da inserire; `[DA VERIFICARE: …]` un'affermazione da confermare (anche rispetto a cosa l'azienda consente di citare). Le citazioni sono nel formato `[Autore, anno]`; i riferimenti completi, con link alla fonte, sono in [`../99-bibliografia.md`](../99-bibliografia.md).

---

## Tematiche e fonti del capitolo

| Tema | Perché serve una fonte | Riferimenti |
|------|------------------------|-------------|
| Document AI e classificazione documentale | Inquadrare il problema come area di ricerca consolidata, non solo come esigenza aziendale | [Cui et al., 2021] |
| Classificazione di documenti nel settore assicurativo | Mostrare che il problema è studiato proprio in questo dominio, con OCR rumoroso e documenti eterogenei | [Fournogerakis et al., 2021], [Cheng et al., 2026] |
| Segmentazione di flussi di pagine | Giustificare il concetto di "segmento" (più documenti in un unico file) | [Wiedemann e Heyer, 2021] |
| LLM come classificatori zero-shot e annotatori | Spiegare perché in produzione si usa un LLM e perché le sue etichette sono credibili | [Brown et al., 2020], [Gilardi et al., 2023] |
| Costo delle API degli LLM | Sostenere l'argomento economico | [Chen et al., 2024a] |
| Deriva del comportamento degli LLM nel tempo | Sostenere l'argomento della dipendenza dal fornitore | [Chen et al., 2024b] |
| Dati sanitari e minimizzazione | Sostenere l'argomento di governo del dato | [Regolamento (UE) 2016/679] |
| Modelli piccoli specializzati e LLM | Mostrare che l'ipotesi "un modello piccolo addestrato può bastare" ha fondamento in letteratura | [Bucher e Martini, 2024], [Edwards e Camacho-Collados, 2024], [Belcak et al., 2025] |
| Distillazione: definizione e varianti | Definire il termine e collocare il caso di studio (black-box, etichette dure) | [Buciluǎ et al., 2006], [Hinton et al., 2015], [Kim e Rush, 2016], [Xu et al., 2024] |
| Etichette storiche e cambiamento di distribuzione | Spiegare perché la natura storica delle etichette limita le conclusioni | [Moreno-Torres et al., 2012], [Chen et al., 2024b] |
| Silver labels, rumore e fedeltà | Spiegare cosa significa valutare contro le etichette del teacher | [Rebholz-Schuhmann et al., 2010], [Frénay e Verleysen, 2014], [Northcutt et al., 2021b], [Stanton et al., 2021] |
| Leakage e riproducibilità | Motivare split raggruppato per documento e tracciamento degli esperimenti | [Kapoor e Narayanan, 2023], [Sculley et al., 2015] |
| Baseline forti | Motivare l'ottimizzazione di TF-IDF con la stessa cura degli SLM | [Lin, 2018], [Salton e Buckley, 1988] |
| Strumenti usati | Citare metodi e modelli nominati nell'approccio | [Hu et al., 2022], [Qwen Team, 2025], [Northcutt et al., 2021a] |

---

## 1.1 Contesto

Il settore assicurativo è tra quelli che producono e consumano più documenti. La gestione di una pratica, che sia la liquidazione di un sinistro, il rimborso di una spesa sanitaria o la verifica di una copertura, richiede di raccogliere, leggere e interpretare materiale eterogeneo: moduli di denuncia, constatazioni amichevoli, referti, prescrizioni, lettere di dimissioni ospedaliere, fatture, scontrini, ricevute, ticket del Servizio Sanitario Nazionale. Questi documenti arrivano in larga parte come scansioni o fotografie, spesso raggruppati in un unico file che contiene più documenti diversi, con qualità di acquisizione variabile e talvolta con parti scritte a mano.

L'elaborazione automatica di documenti di questo tipo è oggetto di un'area di ricerca specifica, nota come *Document AI* o *Document Intelligence*, che comprende l'analisi del layout, l'estrazione di informazioni, la risposta a domande sui documenti e la loro classificazione [Cui et al., 2021]. Il settore assicurativo è uno dei domini applicativi tipici. [Fournogerakis et al., 2021] descrivono, su documenti forniti da una compagnia assicurativa, la classificazione automatica del tipo di documento allegato a una pratica, sia a partire dall'immagine sia dal testo estratto con OCR. Più di recente [Cheng et al., 2026] presentano una pipeline in produzione per i documenti di rimborso sanitario, in cui la classificazione del tipo di documento è il passaggio che decide lo schema di estrazione dei campi e la completezza della pratica.

Prima di poter estrarre le informazioni utili da un documento è infatti necessario sapere *che cosa* sia. La classificazione documentale è il primo anello della catena di automazione: da essa dipendono l'instradamento della pratica, le regole di estrazione dei dati, i controlli di conformità e, in ultima analisi, i tempi di risposta al cliente.

Nel contesto aziendale in cui si colloca questo lavoro `[DA COMPLETARE: nome o descrizione dell'azienda e del prodotto, nei limiti di quanto citabile]`, la classificazione avviene su due livelli. Ogni file viene prima suddiviso in **segmenti**, cioè gruppi di pagine contigue che costituiscono un singolo documento logico. In letteratura questo passaggio è noto come *page stream segmentation*, la separazione di un flusso di pagine scansionate in documenti coerenti [Wiedemann e Heyer, 2021]. Il testo di ciascun segmento viene estratto tramite OCR. A ciascun segmento viene poi assegnata una **macrocategoria** (ad esempio *documentazione medica* o *documento di spesa*) e, all'interno di questa, una **microcategoria** che ne specifica il tipo (ad esempio *referto del pronto soccorso* o *scontrino*). La tassonomia considerata in questa tesi comprende 4 macrocategorie e 19 microcategorie.

In produzione entrambi i livelli sono affidati a un modello linguistico di grandi dimensioni (*Large Language Model*, LLM) di tipo commerciale, interrogato tramite API con un prompt che descrive le categorie ammesse `[DA VERIFICARE: citabilità del modello specifico, attualmente Claude Sonnet a temperatura 0]`. È una scelta coerente con lo stato dell'arte: dagli LLM della generazione di GPT-3 in poi, è possibile risolvere compiti di classificazione descrivendoli in linguaggio naturale, senza addestramento specifico [Brown et al., 2020], e su diversi compiti di annotazione testuale gli LLM superano per accuratezza gli annotatori umani reclutati tramite crowdsourcing, a un costo molto inferiore [Gilardi et al., 2023]. La soluzione funziona, e la qualità delle sue decisioni è quella che l'azienda considera oggi accettabile per l'operatività.

## 1.2 Il problema

L'uso di un LLM di frontiera per un compito di classificazione ha però costi che crescono con il volume.

Il primo è **economico**. Ogni segmento classificato comporta una chiamata a un servizio esterno, con un costo proporzionale al numero di token elaborati, e i segmenti possono essere lunghi: referti e lettere di dimissioni superano facilmente le migliaia di token. [Chen et al., 2024a] mostrano che i prezzi delle API dei diversi LLM commerciali possono differire di due ordini di grandezza e che, su grandi collezioni di testi, l'uso del modello più potente per ogni richiesta è costoso; tra le strategie di riduzione dei costi indicano esplicitamente l'approssimazione dell'LLM con un modello più economico addestrato sulle sue risposte, che è esattamente l'idea perseguita in questa tesi.

Il secondo è di **latenza**: la risposta dipende dai tempi di un servizio remoto, non controllabili dall'azienda.

Il terzo riguarda la **dipendenza da un fornitore esterno**. Modifiche al modello, ai prezzi o alle condizioni di servizio si riflettono direttamente sul processo. [Chen et al., 2024b] hanno documentato che il comportamento di uno "stesso" servizio LLM può cambiare in modo sostanziale nell'arco di pochi mesi: confrontando due versioni di GPT-4 a distanza di tre mesi hanno osservato variazioni rilevanti di accuratezza e una minore aderenza alle istruzioni. Per un classificatore in produzione questo significa che le decisioni possono cambiare senza che nessuno abbia modificato il sistema, e senza una rivalidazione esplicita.

Infine c'è un tema di **governo del dato**. I documenti contengono informazioni personali e, nel caso della documentazione medica, dati relativi alla salute, che il Regolamento generale sulla protezione dei dati classifica tra le categorie particolari soggette a tutele rafforzate (art. 9) e per i quali vale il principio di minimizzazione (art. 5) [Regolamento (UE) 2016/679]. Gli stessi vincoli sono citati da [Cheng et al., 2026] come ragione per preferire, nel trattamento di documenti sanitari, modelli eseguibili internamente a servizi esterni.

`[DA COMPLETARE: ordine di grandezza dei volumi giornalieri/mensili e, se citabile, del costo per segmento o mensile della classificazione.]`

Dal punto di vista del compito, però, la scelta della microcategoria è un problema chiuso: data la macrocategoria, il modello deve scegliere tra un numero ridotto di alternative (da 3 a 6). Non richiede di generare testo, di ragionare su più documenti né di conoscere il mondo oltre il contenuto del segmento. È quindi naturale chiedersi se la capacità generale di un LLM di frontiera sia davvero necessaria. La letteratura recente suggerisce di no: su compiti di classificazione testuale con dati di addestramento disponibili, modelli molto più piccoli addestrati sul compito superano in modo consistente gli LLM usati con il solo prompting [Bucher e Martini, 2024; Edwards e Camacho-Collados, 2024]. Più in generale, è stato sostenuto che per compiti ripetitivi, circoscritti e poco variabili i modelli piccoli e specializzati siano la scelta più adatta ed economica [Belcak et al., 2025]. Resta da verificare se ciò valga anche nel caso in esame, con testo OCR rumoroso, etichette di produzione e classi definite da esigenze operative.

## 1.3 Obiettivo: distillare il classificatore di produzione

L'obiettivo della tesi è valutare la possibilità di **distillare** il classificatore di produzione in un modello leggero, eseguibile internamente, che ne riproduca le decisioni sulla microcategoria con una qualità compatibile con quella attualmente accettata.

Il termine *distillazione* è usato nel senso ampio introdotto dalla letteratura sulla compressione dei modelli. [Buciluǎ et al., 2006] hanno proposto di usare un modello grande e costoso (nel loro caso un ensemble di classificatori) per etichettare un ampio insieme di dati, e di addestrare su queste etichette un modello più piccolo e veloce, che ne approssima la funzione con perdite di qualità contenute. Il modello grande è detto *teacher*, quello piccolo *student*. [Hinton et al., 2015] hanno poi formalizzato la *knowledge distillation* usando come obiettivo non le sole etichette del teacher, ma le sue probabilità su tutte le classi. In entrambe le formulazioni l'architettura dello student è libera: ciò che conta è che impari la funzione calcolata dal teacher.

Nel caso in esame la distillazione ha tre caratteristiche che è bene dichiarare subito, perché ciascuna condiziona in modo diverso l'interpretazione dei risultati.

**1. È di tipo black-box e a etichette dure.** Del teacher si conoscono soltanto le decisioni finali (la microcategoria scelta), non le probabilità associate alle alternative né le rappresentazioni interne. È la situazione tipica quando il teacher è un LLM commerciale accessibile solo tramite API, che la letteratura chiama distillazione *black-box* [Xu et al., 2024]. Addestrare lo student sulle sole risposte del teacher corrisponde alla variante più semplice, nota come distillazione a livello di sequenza [Kim e Rush, 2016].

*Perché conta.* Nella formulazione di [Hinton et al., 2015], le probabilità assegnate dal teacher alle classi sbagliate (la cosiddetta *dark knowledge*) indicano quali classi il teacher considera simili e trasferiscono allo student più informazione delle sole etichette. Con etichette dure questa informazione si perde: lo student non sa se il teacher era sicuro o incerto, e non può distinguere un caso netto da uno ambiguo. D'altra parte, proprio perché servono solo coppie (testo, etichetta), lo student può essere *qualsiasi* classificatore supervisionato, da un modello lineare a uno SLM. È questa proprietà che rende possibile confrontare student di natura molto diversa sugli stessi dati.

**2. Le etichette sono storiche.** Non sono state generate appositamente per l'addestramento, ma provengono dall'operatività ordinaria del sistema in produzione in un periodo di raccolta definito.

*Perché conta.* In primo luogo, lo student vede solo i documenti effettivamente arrivati in quel periodo. Nella proposta originale di [Buciluǎ et al., 2006] il teacher veniva interrogato anche su dati generati artificialmente, per coprire meglio lo spazio degli input; qui questa possibilità non c'è. In secondo luogo, se dopo il periodo di raccolta la distribuzione dei documenti cambia (nuovi formati, nuovi fornitori, stagionalità), i risultati misurati possono non valere più: è il problema noto come *dataset shift* [Moreno-Torres et al., 2012]. In terzo luogo, la versione del teacher che ha prodotto le etichette non è registrata nei dati, e il comportamento di un servizio LLM può cambiare nel tempo [Chen et al., 2024b]: il "teacher" da imitare non è quindi garantito essere un'unica funzione stabile.

**3. Non esiste un insieme di riferimento annotato manualmente.** Le etichette del teacher sono *silver labels*, termine introdotto per indicare annotazioni prodotte da sistemi automatici anziché da esperti umani (*gold standard*) [Rebholz-Schuhmann et al., 2010]: plausibilmente corrette nella grande maggioranza dei casi, ma non verificate.

*Perché conta.* Tutte le metriche riportate misurano l'**accordo tra student e teacher**, ovvero la sua *fedeltà* [Stanton et al., 2021], e non l'accuratezza rispetto a una verità assoluta. Ne seguono tre conseguenze. La prima è che un errore del teacher replicato dallo student viene contato come successo, e un errore del teacher corretto dallo student viene contato come errore. La seconda è che le etichette contengono inevitabilmente rumore, che riduce le prestazioni misurabili e può influenzare l'addestramento [Frénay e Verleysen, 2014]. La terza, meno intuitiva, è che il rumore nelle etichette di test può alterare la *classifica* dei modelli: [Northcutt et al., 2021b] mostrano che, su benchmark noti, correggendo gli errori di etichettatura del test modelli meno capaci risultano preferibili a modelli più capaci. Il confronto tra student di complessità diversa va quindi letto con questa cautela.

Il terzo punto non è solo un limite: definisce il criterio di successo in termini operativi. Se lo student concorda con il teacher in misura paragonabile a quella con cui il teacher è oggi accettato, può sostituirlo almeno sulle categorie dove l'accordo è alto, senza modificare il livello di servizio percepito.

## 1.4 Domande di ricerca

Il lavoro si articola attorno a quattro domande.

- **DR1.** Uno student leggero può riprodurre le decisioni del classificatore di produzione sulla microcategoria con un accordo sufficiente per l'uso operativo?
- **DR2.** A parità di dati, split e metrica, il fine-tuning di uno *Small Language Model* (SLM) offre un vantaggio rispetto a un classificatore lessicale classico ben ottimizzato?
- **DR3.** Per quali macrocategorie la distillazione verso un modello leggero è affidabile e per quali no, e che cosa nei dati spiega la differenza?
- **DR4.** Quale compromesso emerge tra qualità, costo di addestramento e inferenza e complessità operativa tra le alternative considerate?

## 1.5 Approccio

Rispondere a queste domande in modo credibile richiede, prima ancora dei modelli, dati affidabili e un protocollo di confronto rigoroso. Il lavoro si è quindi sviluppato in quattro fasi, che corrispondono alla struttura della tesi.

**Preparazione dei dati.** È stata costruita una pipeline che estrae dal sistema di produzione i segmenti con il relativo testo OCR e l'etichetta assegnata dal teacher, li pulisce e li anonimizza, sostituendo i dati personali con valori surrogati realistici. Il risultato è un corpus di circa 116.000 segmenti nel perimetro della tassonomia, ridotto a circa 112.000 dopo le regole di pulizia: rimozione di testi vuoti, di duplicati con etichette in conflitto e di esempi sospetti di errore di etichettatura, individuati con la tecnica del *confident learning* [Northcutt et al., 2021a].

**Analisi esplorativa.** Prima di addestrare qualsiasi modello, un'analisi esplorativa ha valutato se il testo contenga informazione sufficiente a distinguere le microcategorie, quanto siano coerenti le etichette del teacher e quali rischi presentino i dati: forte sbilanciamento tra classi, segmenti molto lunghi, duplicati, variazioni nel tempo. Già in questa fase, sonde lineari su rappresentazioni TF-IDF [Salton e Buckley, 1988] indicavano che una parte rilevante del segnale è di natura lessicale.

**Framework sperimentale.** È stato sviluppato un framework di gestione degli esperimenti che rende ogni confronto riproducibile e verificabile. Lo split tra addestramento e test è fisso, condiviso da tutti i modelli e raggruppato per documento, così che segmenti dello stesso documento non finiscano in insiemi diversi: la separazione imperfetta tra dati di addestramento e di test è infatti la forma più comune di *data leakage*, che porta a sovrastimare le prestazioni [Kapoor e Narayanan, 2023]. Configurazioni dichiarative, prompt versionati e un manifest che registra per ogni esperimento l'impronta dei dati, dello split e della configurazione rispondono invece a un problema noto dei sistemi di machine learning, in cui la gestione delle configurazioni e delle dipendenze dai dati è una fonte ricorrente di errori e di debito tecnico [Sculley et al., 2015]. Due risultati sono considerati confrontabili solo se condividono lo stesso insieme di test.

**Esperimenti.** La sperimentazione ha seguito un percorso a imbuto, in cui ogni passo motiva il successivo. Si è partiti da baseline di riferimento: classificatore casuale, classe maggioritaria, SLM senza addestramento (*zero-shot*) e TF-IDF con regressione logistica. Tra queste, il modello lessicale è risultato il più promettente. Si è quindi verificata l'ipotesi che uno SLM addestrato sul compito potesse superarlo, applicando il fine-tuning con LoRA [Hu et al., 2022] a un modello della famiglia Qwen3 [Qwen Team, 2025]: lo SLM addestrato migliora nettamente rispetto alla versione zero-shot, ma resta al di sotto del modello lessicale. Infine il modello TF-IDF è stato ottimizzato in modo sistematico, con ricerca degli iperparametri in validazione incrociata e valutazione su un test mai utilizzato in precedenza. Questo passaggio non è un dettaglio: confrontare un metodo nuovo con una baseline non ottimizzata è una delle cause più frequenti di progressi apparenti che non reggono a una verifica [Lin, 2018].

## 1.6 Sintesi dei risultati

`[DA COMPLETARE a risultati definitivi; bozza da adattare.]`

Il risultato principale è che, sulle macrocategorie analizzate, **il modello più semplice basta**. Un classificatore TF-IDF con regressione logistica, opportunamente ottimizzato, raggiunge un accordo elevato con il teacher su *documentazione medica* (macro-F1 `[X]`) e su *documento di spesa* (macro-F1 `[X]`), superando lo SLM fine-tunato a fronte di costi di addestramento e di inferenza di ordini di grandezza inferiori e senza bisogno di GPU in produzione. `[DA COMPLETARE: esito su denuncia e documento di spesa medica.]`

Il risultato è coerente con l'esperienza di altri sistemi in produzione nello stesso dominio: anche [Cheng et al., 2026], nella loro pipeline per documenti di rimborso sanitario, adottano un classificatore TF-IDF con regressione logistica, scelto dopo un confronto con modelli più complessi. L'analisi dei dati aiuta a spiegarlo. Le microcategorie sono in larga parte caratterizzate da segnali lessicali espliciti (intestazioni, diciture fiscali, terminologia clinica), che i modelli a n-grammi catturano in modo diretto e robusto al rumore dell'OCR. Gli errori residui si concentrano su coppie di classi semanticamente vicine e sulle categorie residuali "altro", dove anche la coerenza delle etichette del teacher è più bassa.

## 1.7 Contributi

I contributi del lavoro sono sia ingegneristici sia sperimentali.

1. **Una pipeline di preparazione dei dati** per l'estrazione, la pulizia e l'anonimizzazione di segmenti documentali assicurativi, che rende utilizzabili per l'addestramento dati reali contenenti informazioni personali e sanitarie.
2. **Una pipeline di analisi esplorativa** orientata alle decisioni, che produce un corpus curato e versionato e misura in anticipo la fattibilità del compito e i rischi legati alle etichette.
3. **Un framework di experiment tracking** che garantisce confronti allineati tra modelli molto diversi (classici e neurali) e la tracciabilità di ogni risultato rispetto a dati, split e configurazione.
4. **Uno studio comparativo** tra baseline, SLM zero-shot, SLM fine-tunato e modello lessicale ottimizzato, condotto con lo stesso protocollo, che mostra come per questo compito un modello classico sia la scelta più conveniente.
5. **Una raccomandazione operativa** su come e dove sostituire il classificatore di produzione, con i limiti che derivano dall'assenza di un insieme di riferimento annotato manualmente.

## 1.8 Struttura della tesi

Il **Capitolo 2** introduce i concetti necessari: classificazione di testi e documenti, rappresentazioni TF-IDF e modelli lineari, Small Language Models e fine-tuning efficiente, knowledge distillation e apprendimento da etichette rumorose.

Il **Capitolo 3** descrive i dati e la pipeline di preparazione: provenienza dei segmenti, tassonomia, estrazione, pulizia, anonimizzazione e regole di curation che producono il corpus finale.

Il **Capitolo 4** presenta l'analisi esplorativa: distribuzione delle classi, qualità e lunghezza dei testi, segnali lessicali, duplicati, coerenza delle etichette e variazioni temporali, con le decisioni che ne sono derivate.

Il **Capitolo 5** descrive il framework sperimentale: gestione delle configurazioni, costruzione dello split, prompt, metriche, tracciamento degli esperimenti e infrastruttura di calcolo.

Il **Capitolo 6** riporta gli esperimenti e i risultati, seguendo il percorso dalle baseline al fine-tuning dello SLM fino all'ottimizzazione del modello TF-IDF, con l'analisi per macrocategoria.

Il **Capitolo 7** discute i risultati: perché il modello lessicale prevale, dove fallisce, quale compromesso tra qualità e costo emerge e quali sono i limiti della valutazione.

Il **Capitolo 8** riassume le risposte alle domande di ricerca e indica i possibili sviluppi futuri.

---

## Note per la revisione

- Verificare con l'azienda cosa si può citare: nome dell'azienda, del prodotto, del modello teacher, volumi e costi.
- La sezione 1.6 va riscritta quando ci sono i numeri definitivi delle quattro macro.
- Valutare una figura in 1.1 o 1.3: schema *file → segmentazione → OCR → teacher (macro → micro) → silver labels → student*.
- [Cheng et al., 2026] e [Belcak et al., 2025] sono preprint arXiv (il secondo è un *position paper*): citarli come tali e, se il relatore preferisce solo fonti pubblicate con revisione, sostituirli o spostarli in nota.
