# Capitolo 2 — Background e stato dell'arte

**Stato:** prima stesura  
**Estensione target:** ~15–20 pagine

> Le citazioni sono nel formato `[Autore, anno]`; l'elenco completo è in fondo al capitolo. Prima della consegna verificare ogni riferimento (titolo, sede, anno) e uniformarlo allo stile bibliografico richiesto dall'ateneo.

---

Questo capitolo introduce i concetti su cui si basa il lavoro. La sezione 2.1 inquadra la classificazione di testi e documenti; la 2.2 descrive le rappresentazioni lessicali e i modelli lineari, che costituiscono lo student risultato migliore; la 2.3 presenta i modelli linguistici, piccoli e grandi, e il loro uso per la classificazione; la 2.4 il fine-tuning efficiente; la 2.5 la knowledge distillation; la 2.6 l'apprendimento da etichette rumorose. La sezione 2.7 posiziona il lavoro rispetto alla letteratura.

## 2.1 Classificazione di testi e documenti

La classificazione testuale consiste nell'assegnare a un testo una o più etichette prese da un insieme predefinito. È uno dei problemi più studiati dell'elaborazione del linguaggio naturale e, nelle sue forme applicate, uno dei più diffusi nell'industria: smistamento di email e ticket, rilevamento di spam, analisi del sentimento, categorizzazione di notizie e documenti [Sebastiani, 2002].

### 2.1.1 Classificazione di documenti aziendali

Nel caso dei documenti aziendali (fatture, moduli, certificati, corrispondenza) il problema ha tre caratteristiche che lo distinguono dalla classificazione di testi "nativi digitali".

La prima è che **l'input è il risultato di un'acquisizione**. I documenti sono spesso scansioni o fotografie, e il testo disponibile è quello prodotto da un sistema di riconoscimento ottico dei caratteri (OCR). Ne derivano errori di riconoscimento, ordine di lettura alterato in presenza di tabelle e colonne, parti scritte a mano riconosciute in modo parziale.

La seconda è che **l'informazione non è solo testuale**. Il tipo di un documento è spesso riconoscibile dall'impaginazione (un'intestazione con logo, una tabella di importi, un modulo prestampato) prima ancora che dal contenuto. Per questo una linea di ricerca consolidata combina testo, posizione e immagine: dataset come RVL-CDIP [Harley et al., 2015] e modelli come LayoutLM [Xu et al., 2020] e le sue evoluzioni sfruttano la struttura visiva del documento. In questo lavoro si usa solo il testo OCR, sia per vincoli sui dati disponibili sia perché lo scopo è replicare un teacher che opera anch'esso sul testo.

La terza è che **le etichette sono legate a un processo**. Le categorie non sono generiche ("sport", "politica"), ma riflettono le esigenze operative di un'organizzazione. Includono quindi distinzioni sottili (una *fattura* rispetto a una *ricevuta di pagamento*) e classi residuali ("altro") che raccolgono tutto ciò che non rientra nelle categorie specifiche.

### 2.1.2 Classificazione gerarchica

Quando le etichette sono organizzate in una gerarchia, come le macro e microcategorie di questo lavoro, si parla di classificazione gerarchica [Silla e Freitas, 2011]. Gli approcci si distinguono in *piatti*, che ignorano la gerarchia e predicono direttamente le foglie, e *locali*, che addestrano un classificatore per ciascun nodo o livello e scendono lungo l'albero.

In questo lavoro la macrocategoria è già nota in input, perché assegnata dallo step precedente della catena di produzione. Il problema si riduce quindi a quattro sotto-problemi indipendenti, uno per macrocategoria, ciascuno con un numero ridotto di classi (da 3 a 6). Questa scelta corrisponde all'approccio locale per nodo genitore e ha due conseguenze pratiche: ogni classificatore vede solo le classi ammesse per la propria macro, ed errori della macro non vengono valutati, perché fuori dal perimetro del compito.

### 2.1.3 Metriche in presenza di sbilanciamento

Nei dati reali le classi sono quasi sempre sbilanciate. L'accuratezza è allora poco informativa: un classificatore che predice sempre la classe più frequente può ottenere valori alti senza aver appreso nulla. Per questo si usa la **macro-F1**, cioè la media non pesata delle F1 delle singole classi, che dà lo stesso peso a classi rare e frequenti [Sokolova e Lapalme, 2009]. La F1 pesata per supporto e l'accuratezza vengono riportate come metriche complementari. Poiché il test è un campione finito, le metriche vanno accompagnate da una stima dell'incertezza; il ricampionamento bootstrap [Efron e Tibshirani, 1993] permette di ottenere intervalli di confidenza senza ipotesi sulla distribuzione della metrica.

## 2.2 Rappresentazioni lessicali e modelli lineari

### 2.2.1 Bag-of-words e TF-IDF

La rappresentazione più semplice di un testo è il *bag-of-words*: il testo viene trasformato in un vettore con una componente per ogni termine del vocabolario, ignorando l'ordine. Lo schema **TF-IDF** (*term frequency – inverse document frequency*) pesa ciascun termine in modo proporzionale alla sua frequenza nel documento e inversamente proporzionale alla sua diffusione nel corpus [Salton e Buckley, 1988]:

\[
\text{tfidf}(t, d) = \text{tf}(t, d) \cdot \log \frac{N}{\text{df}(t)}
\]

dove \(\text{tf}(t,d)\) è la frequenza del termine \(t\) nel documento \(d\), \(N\) il numero di documenti e \(\text{df}(t)\) il numero di documenti che contengono \(t\). I termini molto comuni ricevono peso basso, quelli caratteristici di pochi documenti peso alto. Varianti diffuse sono la frequenza sublineare (\(1 + \log \text{tf}\)), che attenua l'effetto delle ripetizioni, e la normalizzazione L2 del vettore, che rende confrontabili testi di lunghezza diversa.

I "termini" non devono essere necessariamente parole. Si possono usare **n-grammi di parole** (sequenze di \(n\) parole consecutive, che catturano espressioni come "pronto soccorso" o "ricevuta fiscale") oppure **n-grammi di caratteri** (sequenze di \(n\) caratteri). Questi ultimi hanno proprietà utili per testi rumorosi: un errore OCR che altera una lettera distrugge la parola intera, ma lascia intatti molti degli n-grammi di caratteri che la compongono. Sono inoltre robusti a variazioni morfologiche, abbreviazioni e parole fuori vocabolario [Cavnar e Trenkle, 1994]. L'effetto degli errori OCR sulle prestazioni dei modelli NLP è stato studiato in modo sistematico [van Strien et al., 2020], con risultati che dipendono fortemente dal compito: la classificazione a livello di documento è in genere tra i compiti più robusti.

### 2.2.2 Classificatori lineari

Su rappresentazioni TF-IDF, ad alta dimensionalità e sparse, i classificatori lineari funzionano bene: le classi tendono a essere linearmente separabili in spazi con centinaia di migliaia di dimensioni, e i modelli lineari sono veloci da addestrare e da applicare. La **regressione logistica** multinomiale modella la probabilità di ciascuna classe come

\[
P(y = k \mid \mathbf{x}) = \frac{\exp(\mathbf{w}_k^\top \mathbf{x} + b_k)}{\sum_j \exp(\mathbf{w}_j^\top \mathbf{x} + b_j)}
\]

e viene addestrata minimizzando l'entropia incrociata con un termine di regolarizzazione, il cui peso inverso è controllato dal parametro \(C\). Le macchine a vettori di supporto lineari [Joachims, 1998] sono l'alternativa classica, con prestazioni simili. La regressione logistica ha il vantaggio di produrre probabilità, utili per stimare la confidenza della predizione e per applicare soglie.

In presenza di classi sbilanciate si può pesare la funzione di perdita in modo inversamente proporzionale alla frequenza delle classi (*class weighting*), così che gli errori sulle classi rare contino di più.

### 2.2.3 Baseline forti

Una lezione ricorrente della letteratura è che le baseline lineari ben configurate sono difficili da battere. [Wang e Manning, 2012] mostrano che semplici modelli su bigrammi sono competitivi con metodi molto più complessi nella classificazione di testi brevi. Con l'avvento dei modelli neurali il divario si è ridotto su molti benchmark accademici, ma in contesti applicativi con molti dati etichettati, classi definite da segnali lessicali e vincoli di costo, i modelli TF-IDF restano un riferimento obbligato. Più in generale, diversi lavori hanno evidenziato come la mancata ottimizzazione delle baseline porti a sovrastimare i guadagni dei metodi proposti [Lin, 2018]. Per questo motivo, in questo lavoro la baseline TF-IDF viene ottimizzata con la stessa cura riservata ai modelli neurali.

## 2.3 Modelli linguistici per la classificazione

### 2.3.1 Dai modelli encoder ai modelli generativi

L'architettura Transformer [Vaswani et al., 2017] ha cambiato il modo di rappresentare il testo. I modelli **encoder** pre-addestrati come BERT [Devlin et al., 2019] e successori (RoBERTa, XLM-RoBERTa per il multilingue, ModernBERT [Warner et al., 2024]) producono rappresentazioni contestuali che, con un fine-tuning supervisionato e una testa di classificazione, hanno stabilito lo stato dell'arte nella classificazione testuale [Sun et al., 2019]. Un loro limite pratico è la lunghezza massima dell'input, storicamente 512 token, oggi estesa a diverse migliaia nei modelli più recenti.

I modelli **decoder** generativi, addestrati a predire il token successivo e poi allineati a seguire istruzioni, hanno reso possibile un paradigma diverso: il compito viene descritto in linguaggio naturale nel prompt, e il modello risponde con l'etichetta. Con modelli sufficientemente grandi questo funziona anche senza esempi (*zero-shot*) o con pochi esempi nel prompt (*few-shot*, *in-context learning*) [Brown et al., 2020]. È il paradigma usato dal teacher di produzione.

### 2.3.2 LLM come annotatori

La qualità raggiunta dagli LLM di frontiera nei compiti di classificazione ha portato a usarli come annotatori. [Gilardi et al., 2023] riportano che ChatGPT supera gli annotatori di piattaforme di crowdsourcing su diversi compiti di annotazione testuale, a un costo molto inferiore; [Wang et al., 2021] mostrano come l'etichettatura con GPT-3 possa ridurre i costi di annotazione per l'addestramento di modelli più piccoli. Allo stesso tempo, le etichette prodotte dagli LLM contengono errori sistematici, sono sensibili al prompt e possono cambiare tra versioni del modello. In questo lavoro le etichette del teacher non sono state prodotte per l'annotazione, ma sono l'output stesso del sistema in produzione: rappresentano quindi esattamente il comportamento da replicare.

### 2.3.3 Small Language Models

Con *Small Language Model* (SLM) si indicano modelli generativi con un numero di parametri nell'ordine di pochi miliardi o meno, progettati per girare su hardware contenuto [Lu et al., 2024]. Famiglie open-weights come Qwen3 [Qwen Team, 2025], Gemma 3 [Gemma Team, 2025], SmolLM [Allal et al., 2025] e Phi offrono modelli tra 0,5 e 4 miliardi di parametri, eseguibili su una singola GPU e, in forma quantizzata, anche su CPU.

Usati in modalità zero-shot, gli SLM sono in genere nettamente inferiori ai modelli di frontiera su compiti che richiedono conoscenza del dominio o istruzioni complesse. Il loro interesse sta nella possibilità di essere **specializzati** con un fine-tuning su dati del compito, a un costo accessibile. Diversi studi hanno mostrato che modelli piccoli addestrati su un compito specifico possono raggiungere o superare modelli molto più grandi usati con il prompting [Hsieh et al., 2023; Bucher e Martini, 2024]. Altri hanno osservato che, per la classificazione testuale con dati etichettati sufficienti, gli encoder fine-tunati restano spesso superiori ai modelli generativi, sia in qualità sia in costo [Edwards e Camacho-Collados, 2024]. Questa tensione è esattamente quella che il presente lavoro esplora nel proprio dominio.

### 2.3.4 Aspetti pratici dei modelli generativi per la classificazione

Usare un modello generativo come classificatore pone alcuni problemi specifici.

- **Vincolo sull'output.** Il modello può rispondere con testo che non corrisponde ad alcuna etichetta ammessa. Si può gestire a posteriori, con un parsing della risposta, oppure a priori, con la **generazione vincolata** (*constrained decoding*), che limita i token generabili a quelli che compongono una delle etichette ammesse [Willard e Louf, 2023].
- **Lunghezza del contesto.** Il costo computazionale dell'attenzione cresce con la lunghezza della sequenza. Per segmenti molto lunghi è necessario troncare il testo, scegliendo quale porzione conservare.
- **Template di conversazione.** I modelli allineati si aspettano un formato specifico (messaggi di sistema, utente e assistente), diverso da famiglia a famiglia; differenze apparentemente minori nel template possono cambiare il comportamento.
- **Determinismo.** Per una valutazione riproducibile si usa la decodifica greedy (temperatura 0) e, nei modelli che lo prevedono, si disattiva la modalità di "ragionamento" esplicito.

## 2.4 Fine-tuning efficiente

Il fine-tuning completo di un modello da miliardi di parametri richiede di aggiornare e memorizzare tutti i pesi, con i relativi stati dell'ottimizzatore: un costo in memoria di diverse volte la dimensione del modello. I metodi di *parameter-efficient fine-tuning* (PEFT) riducono drasticamente questo costo aggiornando solo una piccola frazione dei parametri.

### 2.4.1 LoRA

**LoRA** (*Low-Rank Adaptation*) [Hu et al., 2022] congela i pesi pre-addestrati e aggiunge, per alcune matrici del modello (tipicamente le proiezioni dell'attenzione e dei blocchi feed-forward), un aggiornamento a basso rango:

\[
W' = W + \Delta W = W + \frac{\alpha}{r} B A, \qquad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll \min(d, k)
\]

Solo \(A\) e \(B\) vengono addestrate. Con rango \(r\) di poche decine, il numero di parametri addestrabili si riduce a una frazione di punto percentuale, la memoria richiesta cala di conseguenza e l'adattatore risultante occupa pochi megabyte. In inferenza l'aggiornamento può essere fuso nei pesi, senza costo aggiuntivo. **QLoRA** [Dettmers et al., 2023] estende l'approccio caricando il modello base quantizzato a 4 bit, rendendo possibile il fine-tuning di modelli più grandi su una singola GPU.

### 2.4.2 Fine-tuning supervisionato su istruzioni

Per adattare un modello generativo a un compito di classificazione si usa il *supervised fine-tuning* (SFT): ogni esempio viene formattato come una conversazione in cui il prompt descrive il compito e include il testo, e la risposta attesa è l'etichetta. La perdita viene calcolata solo sui token della risposta. Il prompt usato in addestramento deve coincidere con quello usato in valutazione, altrimenti il confronto tra modello prima e dopo il fine-tuning non è attribuibile al solo addestramento.

Tecniche pratiche diffuse sono il *packing*, che concatena più esempi brevi in un'unica sequenza per ridurre lo spreco di calcolo dovuto al padding, e l'*early stopping* sulla perdita di validazione. Librerie come Unsloth ottimizzano questi passaggi per ridurre tempi e memoria.

## 2.5 Knowledge distillation

### 2.5.1 Formulazione classica

L'idea di addestrare un modello piccolo a imitarne uno grande risale a [Bucilă et al., 2006], che, nel lavoro intitolato *Model Compression*, usano un ensemble di modelli come teacher per etichettare un ampio insieme di dati (anche sintetici) e addestrano su questi una singola rete neurale più compatta. Lo student non ha vincoli di architettura: ciò che conta è che impari la funzione calcolata dal teacher.

[Hinton et al., 2015] formalizzano la *knowledge distillation* usando come target le probabilità del teacher ammorbidite da una temperatura \(T\):

\[
\mathcal{L} = (1 - \lambda)\, \mathcal{L}_{CE}(y, p_s) + \lambda\, T^2\, \mathrm{KL}\!\left(p_t^{(T)} \,\|\, p_s^{(T)}\right)
\]

Le probabilità *soft* trasferiscono più informazione delle sole etichette: rivelano quali classi il teacher considera simili (la cosiddetta *dark knowledge*). Successivamente la distillazione è stata applicata ampiamente ai modelli linguistici, ad esempio con DistilBERT [Sanh et al., 2019].

### 2.5.2 Distillazione da LLM

Con gli LLM accessibili solo tramite API, le probabilità del teacher e le sue rappresentazioni interne non sono in genere disponibili. Si parla allora di **distillazione black-box**: lo student viene addestrato sugli output testuali del teacher [Xu et al., 2024]. Nel caso più semplice gli output sono etichette discrete e la distillazione si riduce a un apprendimento supervisionato su *pseudo-etichette* prodotte dal teacher. Varianti più ricche sfruttano anche le spiegazioni generate dal teacher, come nel metodo *Distilling step-by-step* [Hsieh et al., 2023], che usa le motivazioni prodotte dall'LLM come supervisione aggiuntiva e ottiene student molto più piccoli che superano il teacher su alcuni compiti.

Il presente lavoro si colloca nel caso più semplice: distillazione black-box a etichette dure, con etichette storiche di produzione. In questo scenario lo student può essere qualsiasi classificatore supervisionato, incluso un modello lineare su TF-IDF. Valutare student di natura diversa sullo stesso insieme di pseudo-etichette è esattamente ciò che permette di rispondere alla domanda su quale student convenga.

### 2.5.3 Cosa misura la valutazione

Quando le etichette di test provengono dal teacher, la metrica misura la **fedeltà** dello student al teacher, non la sua accuratezza. [Stanton et al., 2021] mostrano che anche nella distillazione classica fedeltà e generalizzazione possono divergere: uno student può generalizzare bene pur non riproducendo fedelmente il teacher, e viceversa. Nel contesto applicativo di questo lavoro la fedeltà è però l'obiettivo dichiarato, perché il comportamento del teacher è quello oggi accettato in produzione. Resta il fatto che il limite superiore dell'accordo misurabile non è 1, ma dipende dalla coerenza interna delle etichette del teacher: se testi praticamente identici ricevono etichette diverse, nessuno student può riprodurle tutte.

## 2.6 Apprendimento da etichette rumorose

Le etichette prodotte da un sistema automatico, così come quelle prodotte da annotatori umani, contengono errori. La letteratura sull'apprendimento con etichette rumorose [Frénay e Verleysen, 2014; Song et al., 2022] distingue rumore *uniforme* (errori casuali indipendenti dalla classe), *dipendente dalla classe* (alcune classi vengono confuse con altre in modo sistematico) e *dipendente dall'istanza* (gli errori si concentrano su esempi ambigui). Le etichette di un LLM rientrano tipicamente negli ultimi due casi: gli errori non sono casuali, ma si concentrano su classi vicine e su documenti ambigui.

Un approccio pratico per individuare gli esempi probabilmente mal etichettati è il **confident learning** [Northcutt et al., 2021], implementato nella libreria cleanlab. L'idea è stimare la distribuzione congiunta tra etichette osservate e "vere" a partire dalle probabilità predette out-of-fold da un classificatore qualsiasi, e segnalare gli esempi in cui il modello assegna con alta confidenza una classe diversa da quella osservata. Questi esempi possono essere rimossi dal training, rivisti manualmente o usati per costruire un insieme di verifica. In questo lavoro il confident learning è usato nella fase di curation dei dati (Capitolo 3) e i risultati sono discussi nell'analisi esplorativa (Capitolo 4).

Un'osservazione importante per l'interpretazione dei risultati è che i modelli più capaci tendono a memorizzare anche il rumore delle etichette [Zhang et al., 2017], mentre modelli più semplici e regolarizzati ne sono meno influenzati. Con etichette silver, quindi, un modello più espressivo non è necessariamente un modello migliore.

## 2.7 Posizionamento del lavoro

La letteratura offre indicazioni in due direzioni. Da un lato, gli SLM fine-tunati sono presentati come un'alternativa efficiente agli LLM di frontiera per compiti specifici, e la distillazione da LLM è un tema di ricerca molto attivo. Dall'altro, le baseline lessicali ben ottimizzate restano competitive nella classificazione di testi con segnali lessicali forti e molti dati etichettati, e il loro costo è di diversi ordini di grandezza inferiore.

Mancano però confronti condotti in condizioni realistiche e controllate su documenti aziendali: testo OCR rumoroso e anonimizzato, tassonomie operative con classi residuali, etichette di produzione non verificate, vincoli di costo reali. I lavori pubblicati si basano in prevalenza su benchmark accademici, con testi puliti ed etichette curate. Inoltre i confronti tra SLM e baseline classiche sono spesso condotti con protocolli non allineati (split diversi, baseline non ottimizzate), che rendono difficile attribuire le differenze osservate.

Il contributo di questo lavoro è un confronto su dati reali, con lo stesso split, la stessa metrica e lo stesso livello di cura nell'ottimizzazione per tutti i modelli, in uno scenario di distillazione da un classificatore LLM in produzione. Il risultato, che un modello lessicale ottimizzato supera lo SLM fine-tunato, non contraddice la letteratura sugli SLM, ma la circoscrive: indica in quali condizioni la capacità aggiuntiva di un modello linguistico non porta benefici misurabili.

---

## Bibliografia del capitolo (da verificare e uniformare)

- Allal, L. B. et al. (2025). *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model*. arXiv:2502.02737.
- Brown, T. et al. (2020). *Language Models are Few-Shot Learners*. NeurIPS.
- Bucher, M. J. J., Martini, M. (2024). *Fine-Tuned "Small" LLMs (Still) Significantly Outperform Zero-Shot Generative AI Models in Text Classification*. arXiv:2406.08660.
- Bucilă, C., Caruana, R., Niculescu-Mizil, A. (2006). *Model Compression*. KDD.
- Cavnar, W. B., Trenkle, J. M. (1994). *N-Gram-Based Text Categorization*. SDAIR.
- Dettmers, T. et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS.
- Devlin, J. et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL.
- Edwards, A., Camacho-Collados, J. (2024). *Language Models for Text Classification: Is In-Context Learning Enough?* LREC-COLING.
- Efron, B., Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Frénay, B., Verleysen, M. (2014). *Classification in the Presence of Label Noise: A Survey*. IEEE TNNLS.
- Gemma Team (2025). *Gemma 3 Technical Report*. arXiv:2503.19786.
- Gilardi, F., Alizadeh, M., Kubli, M. (2023). *ChatGPT Outperforms Crowd Workers for Text-Annotation Tasks*. PNAS.
- Harley, A. W., Ufkes, A., Derpanis, K. G. (2015). *Evaluation of Deep Convolutional Nets for Document Image Classification and Retrieval*. ICDAR.
- Hinton, G., Vinyals, O., Dean, J. (2015). *Distilling the Knowledge in a Neural Network*. NIPS Deep Learning Workshop.
- Hsieh, C.-Y. et al. (2023). *Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes*. Findings of ACL.
- Hu, E. J. et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR.
- Joachims, T. (1998). *Text Categorization with Support Vector Machines: Learning with Many Relevant Features*. ECML.
- Lin, J. (2018). *The Neural Hype and Comparisons Against Weak Baselines*. SIGIR Forum.
- Lu, Z. et al. (2024). *Small Language Models: Survey, Measurements, and Insights*. arXiv:2409.15790.
- Northcutt, C., Jiang, L., Chuang, I. (2021). *Confident Learning: Estimating Uncertainty in Dataset Labels*. JAIR.
- Qwen Team (2025). *Qwen3 Technical Report*. arXiv:2505.09388.
- Salton, G., Buckley, C. (1988). *Term-Weighting Approaches in Automatic Text Retrieval*. Information Processing & Management.
- Sanh, V. et al. (2019). *DistilBERT, a Distilled Version of BERT: Smaller, Faster, Cheaper and Lighter*. NeurIPS EMC² Workshop.
- Sebastiani, F. (2002). *Machine Learning in Automated Text Categorization*. ACM Computing Surveys.
- Silla, C. N., Freitas, A. A. (2011). *A Survey of Hierarchical Classification Across Different Application Domains*. Data Mining and Knowledge Discovery.
- Sokolova, M., Lapalme, G. (2009). *A Systematic Analysis of Performance Measures for Classification Tasks*. Information Processing & Management.
- Song, H. et al. (2022). *Learning from Noisy Labels with Deep Neural Networks: A Survey*. IEEE TNNLS.
- Stanton, S. et al. (2021). *Does Knowledge Distillation Really Work?* NeurIPS.
- Sun, C. et al. (2019). *How to Fine-Tune BERT for Text Classification?* CCL.
- van Strien, D. et al. (2020). *Assessing the Impact of OCR Errors in NLP Tasks*. ICAART.
- Vaswani, A. et al. (2017). *Attention Is All You Need*. NeurIPS.
- Wang, S., Manning, C. D. (2012). *Baselines and Bigrams: Simple, Good Sentiment and Topic Classification*. ACL.
- Wang, S. et al. (2021). *Want To Reduce Labeling Cost? GPT-3 Can Help*. Findings of EMNLP.
- Warner, B. et al. (2024). *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference* (ModernBERT). arXiv:2412.13663.
- Willard, B. T., Louf, R. (2023). *Efficient Guided Generation for Large Language Models*. arXiv:2307.09702.
- Xu, X. et al. (2024). *A Survey on Knowledge Distillation of Large Language Models*. arXiv:2402.13116.
- Xu, Y. et al. (2020). *LayoutLM: Pre-training of Text and Layout for Document Image Understanding*. KDD.
- Zhang, C. et al. (2017). *Understanding Deep Learning Requires Rethinking Generalization*. ICLR.

## Note per la revisione

- Valutare una tabella riassuntiva in 2.7: approcci (TF-IDF + modello lineare, encoder fine-tunato, SLM zero-shot, SLM fine-tunato, LLM di frontiera) confrontati per costo di addestramento, costo di inferenza, hardware, dati richiesti e gestione dei testi lunghi.
- Se il relatore preferisce un capitolo più breve, 2.1.1 e 2.3.4 si possono accorciare.
