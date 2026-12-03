# Bibliografia

Riferimenti completi della tesi, in ordine alfabetico. Nel testo si cita con `[Autore, anno]` (due autori: `[A e B, anno]`; tre o più: `[A et al., anno]`; stesso autore e anno: suffisso `a`, `b`).

Per ogni voce sono indicati il link alla fonte, il tipo di pubblicazione, i capitoli in cui è citata e il contenuto per cui è citata, così da poter controllare che ogni citazione sostenga davvero l'affermazione a cui è associata.

**Legenda tipo:** `rivista` e `conferenza` = pubblicazione con revisione tra pari; `preprint` = non ancora sottoposto a revisione o pubblicato solo su arXiv; `workshop`; `normativa`; `libro`.

**Stato:** tutte le voci di questo file sono state verificate (autori, titolo, sede, anno, DOI) sulla fonte originale. I riferimenti del Capitolo 2 non ancora verificati restano per ora nel capitolo stesso e vengono aggiunti qui man mano che sono controllati.

---

## B

**[Belcak et al., 2025]**  
Belcak, P., Heinrich, G., Diao, S., Fu, Y., Dong, X., Muralidharan, S., Lin, Y. C., Molchanov, P. (2025). *Small Language Models are the Future of Agentic AI*. arXiv:2506.02153.  
Link: https://arxiv.org/abs/2506.02153  
Tipo: preprint (position paper, NVIDIA Research) · Citato in: cap. 1 (§1.2)  
Contenuto: sostiene che per compiti ripetitivi, circoscritti e poco variabili i modelli piccoli (indicativamente sotto i 10 miliardi di parametri) siano sufficienti, più adatti operativamente e più economici degli LLM generalisti; propone un procedimento per sostituire chiamate a un LLM con SLM addestrati sui dati d'uso.

**[Brown et al., 2020]**  
Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., et al. (2020). *Language Models are Few-Shot Learners*. In Advances in Neural Information Processing Systems 33 (NeurIPS 2020), pp. 1877–1901.  
Link: https://proceedings.neurips.cc/paper/2020/hash/1457c0d6bfcb4967418bfb8ac142f64a-Abstract.html  
Tipo: conferenza · Citato in: cap. 1 (§1.1)  
Contenuto: introduce GPT-3 e mostra che un LLM sufficientemente grande risolve compiti descritti solo in linguaggio naturale nel prompt (zero-shot e few-shot), senza aggiornare i pesi.

**[Bucher e Martini, 2024]**  
Bucher, M. J. J., Martini, M. (2024). *Fine-Tuned 'Small' LLMs (Still) Significantly Outperform Zero-Shot Generative AI Models in Text Classification*. arXiv:2406.08660.  
Link: https://arxiv.org/abs/2406.08660  
Tipo: preprint · Citato in: cap. 1 (§1.2)  
Contenuto: su diversi compiti di classificazione testuale, modelli di tipo BERT fine-tunati superano in modo consistente GPT-3.5, GPT-4 e Claude Opus usati in zero-shot. Nota: i modelli "piccoli" dello studio sono encoder (RoBERTa, DeBERTa), non SLM generativi.

**[Buciluǎ et al., 2006]**  
Buciluǎ, C., Caruana, R., Niculescu-Mizil, A. (2006). *Model Compression*. In Proceedings of the 12th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '06), pp. 535–541.  
DOI: https://doi.org/10.1145/1150402.1150464  
Tipo: conferenza · Citato in: cap. 1 (§1.3)  
Contenuto: proposta originale di "comprimere" un modello grande (un ensemble) in uno più piccolo e veloce, addestrando quest'ultimo sulle etichette prodotte dal primo, anche su dati generati artificialmente. Base del paradigma teacher-student.

## C

**[Chen et al., 2024a]**  
Chen, L., Zaharia, M., Zou, J. (2024). *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance*. Transactions on Machine Learning Research (TMLR). Preprint: arXiv:2305.05176.  
Link: https://arxiv.org/abs/2305.05176  
Tipo: rivista · Citato in: cap. 1 (§1.2)  
Contenuto: i prezzi delle API degli LLM commerciali differiscono fino a due ordini di grandezza e l'uso su grandi volumi è costoso; tra le strategie di riduzione dei costi indica l'approssimazione dell'LLM con un modello più economico.

**[Chen et al., 2024b]**  
Chen, L., Zaharia, M., Zou, J. (2024). *How Is ChatGPT's Behavior Changing Over Time?* Harvard Data Science Review, 6(2).  
DOI: https://doi.org/10.1162/99608f92.5317da47  
Tipo: rivista · Citato in: cap. 1 (§1.2, §1.3)  
Contenuto: confrontando versioni di GPT-3.5 e GPT-4 a distanza di tre mesi, documenta variazioni sostanziali di accuratezza e di aderenza alle istruzioni; conclude che il comportamento di uno "stesso" servizio LLM cambia nel tempo e va monitorato.

**[Cheng et al., 2026]**  
Cheng, L., Lu, J., Chan, Y. X., Nguyen, Q. K., Bi, J., Ho, S. (2026). *A Hybrid Architecture for Multi-Stage Claim Document Understanding: Combining Vision-Language Models and Machine Learning for Real-Time Processing*. arXiv:2601.01897.  
Link: https://arxiv.org/abs/2601.01897  
Tipo: preprint (industriale, Fullerton Health) · Citato in: cap. 1 (§1.1, §1.2, §1.6)  
Contenuto: pipeline in produzione per documenti di rimborso sanitario (OCR, classificazione del tipo di documento, estrazione dei campi). Motiva l'uso di modelli interni con i vincoli di privacy sui dati sanitari e con i costi dei modelli grandi; come classificatore adotta TF-IDF con regressione logistica, scelto dopo il confronto con Random Forest e XGBoost.

**[Cui et al., 2021]**  
Cui, L., Xu, Y., Lv, T., Wei, F. (2021). *Document AI: Benchmarks, Models and Applications*. arXiv:2111.08609. Versione in rivista: Journal of Chinese Information Processing, 36(6), 2022, pp. 1–19.  
Link: https://arxiv.org/abs/2111.08609  
Tipo: rassegna (preprint + rivista) · Citato in: cap. 1 (§1.1)  
Contenuto: definisce la Document AI come insieme di tecniche per leggere, comprendere e analizzare documenti aziendali, e ne descrive i compiti principali (analisi del layout, estrazione di informazioni, VQA su documenti, classificazione).

## E

**[Edwards e Camacho-Collados, 2024]**  
Edwards, A., Camacho-Collados, J. (2024). *Language Models for Text Classification: Is In-Context Learning Enough?* In Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024), pp. 10058–10072.  
Link: https://aclanthology.org/2024.lrec-main.879/  
Tipo: conferenza · Citato in: cap. 1 (§1.2)  
Contenuto: su 16 dataset di classificazione, modelli più piccoli fine-tunati sull'intero training set superano gli LLM in zero/one-shot, con un divario che cresce per i problemi multiclasse.

## F

**[Fournogerakis et al., 2021]**  
Fournogerakis, N., Poulos, S., Petsakos, A., Vogiatzis, D. (2021). *Intelligent Document Analysis in the Insurance Market*. In 2021 4th International Conference on Data Science and Information Technology (DSIT 2021), ACM.  
DOI: https://doi.org/10.1145/3478905.3479000  
Tipo: conferenza · Citato in: cap. 1 (§1.1)  
Contenuto: classificazione supervisionata del tipo di documento allegato alle pratiche di una compagnia assicurativa, confrontando un approccio sull'immagine (CNN) e uno sul testo estratto con OCR; descrive i problemi di qualità di acquisizione dei documenti forniti dai clienti.

**[Frénay e Verleysen, 2014]**  
Frénay, B., Verleysen, M. (2014). *Classification in the Presence of Label Noise: A Survey*. IEEE Transactions on Neural Networks and Learning Systems, 25(5), pp. 845–869.  
DOI: https://doi.org/10.1109/TNNLS.2013.2292894  
Tipo: rivista (rassegna) · Citato in: cap. 1 (§1.3)  
Contenuto: definisce il rumore nelle etichette, ne propone una tassonomia e ne discute le conseguenze (calo di accuratezza, modelli più complessi, più dati necessari) e i metodi per gestirlo.

## G

**[Gilardi et al., 2023]**  
Gilardi, F., Alizadeh, M., Kubli, M. (2023). *ChatGPT Outperforms Crowd Workers for Text-Annotation Tasks*. Proceedings of the National Academy of Sciences, 120(30), e2305016120.  
DOI: https://doi.org/10.1073/pnas.2305016120  
Tipo: rivista · Citato in: cap. 1 (§1.1)  
Contenuto: su quattro dataset, ChatGPT in zero-shot supera gli annotatori di MTurk di circa 25 punti di accuratezza, con un costo per annotazione circa trenta volte inferiore.

## H

**[Hinton et al., 2015]**  
Hinton, G., Vinyals, O., Dean, J. (2015). *Distilling the Knowledge in a Neural Network*. NIPS Deep Learning and Representation Learning Workshop. arXiv:1503.02531.  
Link: https://arxiv.org/abs/1503.02531  
Tipo: workshop / preprint · Citato in: cap. 1 (§1.3)  
Contenuto: formalizza la knowledge distillation addestrando lo student sulle probabilità del teacher ammorbidite da una temperatura; le probabilità sulle classi sbagliate (*dark knowledge*) rivelano quali classi il teacher considera simili e trasferiscono più informazione delle etichette dure.

**[Hu et al., 2022]**  
Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., Chen, W. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. In International Conference on Learning Representations (ICLR 2022). arXiv:2106.09685.  
Link: https://openreview.net/forum?id=nZeVKeeFYf9  
Tipo: conferenza · Citato in: cap. 1 (§1.5)  
Contenuto: congela i pesi pre-addestrati e addestra solo matrici di aggiornamento a basso rango, riducendo i parametri addestrabili e la memoria GPU senza perdita di qualità rispetto al fine-tuning completo e senza latenza aggiuntiva in inferenza.

## K

**[Kapoor e Narayanan, 2023]**  
Kapoor, S., Narayanan, A. (2023). *Leakage and the Reproducibility Crisis in Machine-Learning-Based Science*. Patterns, 4(9), 100804.  
DOI: https://doi.org/10.1016/j.patter.2023.100804  
Tipo: rivista · Citato in: cap. 1 (§1.5)  
Contenuto: rassegna di 294 articoli in 17 discipline affetti da *data leakage*; la mancata separazione pulita tra training e test è la prima categoria della tassonomia proposta e porta a sovrastimare le prestazioni.

**[Kim e Rush, 2016]**  
Kim, Y., Rush, A. M. (2016). *Sequence-Level Knowledge Distillation*. In Proceedings of the 2016 Conference on Empirical Methods in Natural Language Processing (EMNLP), pp. 1317–1327.  
DOI: https://doi.org/10.18653/v1/D16-1139  
Tipo: conferenza · Citato in: cap. 1 (§1.3)  
Contenuto: propone di addestrare lo student sulle sequenze prodotte dal teacher (la sua risposta più probabile) anziché sulle distribuzioni token per token; è la forma di distillazione che coincide con il fine-tuning supervisionato sulle risposte del teacher.

## L

**[Lin, 2018]**  
Lin, J. (2018). *The Neural Hype and Comparisons Against Weak Baselines*. ACM SIGIR Forum, 52(2), pp. 40–51.  
DOI: https://doi.org/10.1145/3308774.3308781  
Tipo: rivista (opinione) · Citato in: cap. 1 (§1.5)  
Contenuto: documenta articoli che dichiarano miglioramenti statisticamente significativi rispetto a baseline deboli o non ottimizzate, e argomenta che parte del progresso attribuito ai metodi neurali è illusorio.

## M

**[Moreno-Torres et al., 2012]**  
Moreno-Torres, J. G., Raeder, T., Alaiz-Rodríguez, R., Chawla, N. V., Herrera, F. (2012). *A Unifying View on Dataset Shift in Classification*. Pattern Recognition, 45(1), pp. 521–530.  
DOI: https://doi.org/10.1016/j.patcog.2011.06.019  
Tipo: rivista · Citato in: cap. 1 (§1.3)  
Contenuto: definisce il *dataset shift* come differenza tra le distribuzioni congiunte di training e test e ne unifica la terminologia (covariate shift, prior shift, concept shift).

## N

**[Northcutt et al., 2021a]**  
Northcutt, C. G., Jiang, L., Chuang, I. L. (2021). *Confident Learning: Estimating Uncertainty in Dataset Labels*. Journal of Artificial Intelligence Research, 70, pp. 1373–1411.  
Link: https://www.jair.org/index.php/jair/article/view/12125  
Tipo: rivista · Citato in: cap. 1 (§1.5)  
Contenuto: metodo per stimare la distribuzione congiunta tra etichette osservate e vere a partire da probabilità out-of-sample di un classificatore qualsiasi, e per individuare gli esempi probabilmente mal etichettati. Implementato nella libreria cleanlab, usata nella curation dei dati.

**[Northcutt et al., 2021b]**  
Northcutt, C. G., Athalye, A., Mueller, J. (2021). *Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks*. In Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks 1 (NeurIPS Datasets and Benchmarks 2021). arXiv:2103.14749.  
Link: https://arxiv.org/abs/2103.14749  
Tipo: conferenza · Citato in: cap. 1 (§1.3)  
Contenuto: stima in media almeno il 3,3% di errori di etichettatura nei test set di 10 benchmark diffusi; correggendoli, la classifica dei modelli può invertirsi e modelli meno capaci risultano preferibili.

## Q

**[Qwen Team, 2025]**  
Qwen Team (Yang, A., et al.) (2025). *Qwen3 Technical Report*. arXiv:2505.09388.  
Link: https://arxiv.org/abs/2505.09388  
Tipo: preprint (rapporto tecnico) · Citato in: cap. 1 (§1.5)  
Contenuto: descrive la famiglia Qwen3 (da 0,6 a 235 miliardi di parametri, licenza Apache 2.0), con modalità di ragionamento attivabile o disattivabile e contesto fino a 32.768 token.

## R

**[Rebholz-Schuhmann et al., 2010]**  
Rebholz-Schuhmann, D., Jimeno Yepes, A. J., van Mulligen, E. M., Kang, N., Kors, J., Milward, D., Corbett, P., Buyko, E., Beisswanger, E., Hahn, U. (2010). *CALBC Silver Standard Corpus*. Journal of Bioinformatics and Computational Biology, 8(1), pp. 163–179.  
DOI: https://doi.org/10.1142/S0219720010004562  
Tipo: rivista · Citato in: cap. 1 (§1.3)  
Contenuto: introduce il *silver standard corpus*, un corpus annotato armonizzando le annotazioni di più sistemi automatici, come alternativa più economica al *gold standard* annotato da esperti.

**[Regolamento (UE) 2016/679]**  
Parlamento europeo e Consiglio dell'Unione europea (2016). *Regolamento (UE) 2016/679 relativo alla protezione delle persone fisiche con riguardo al trattamento dei dati personali, nonché alla libera circolazione di tali dati* (Regolamento generale sulla protezione dei dati). Gazzetta ufficiale dell'Unione europea, L 119, 4.5.2016, pp. 1–88.  
Link: https://eur-lex.europa.eu/eli/reg/2016/679/oj  
Tipo: normativa · Citato in: cap. 1 (§1.2)  
Contenuto: art. 5, par. 1, lett. c) (minimizzazione dei dati); art. 9 (dati relativi alla salute tra le categorie particolari di dati personali); considerando 35 (definizione di dati relativi alla salute).

## S

**[Salton e Buckley, 1988]**  
Salton, G., Buckley, C. (1988). *Term-Weighting Approaches in Automatic Text Retrieval*. Information Processing & Management, 24(5), pp. 513–523.  
DOI: https://doi.org/10.1016/0306-4573(88)90021-0  
Tipo: rivista · Citato in: cap. 1 (§1.5)  
Contenuto: riferimento classico per gli schemi di pesatura dei termini, incluso TF-IDF.

**[Sculley et al., 2015]**  
Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., Dennison, D. (2015). *Hidden Technical Debt in Machine Learning Systems*. In Advances in Neural Information Processing Systems 28 (NIPS 2015), pp. 2503–2511.  
Link: https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html  
Tipo: conferenza · Citato in: cap. 1 (§1.5)  
Contenuto: descrive i fattori di rischio specifici dei sistemi di machine learning in produzione, tra cui dipendenze dai dati, debito di configurazione e cambiamenti del mondo esterno.

**[Stanton et al., 2021]**  
Stanton, S., Izmailov, P., Kirichenko, P., Alemi, A. A., Wilson, A. G. (2021). *Does Knowledge Distillation Really Work?* In Advances in Neural Information Processing Systems 34 (NeurIPS 2021). arXiv:2106.05945.  
Link: https://proceedings.neurips.cc/paper/2021/hash/376c6b9ff3bedbbea56751a84fffc10c-Abstract.html  
Tipo: conferenza · Citato in: cap. 1 (§1.3)  
Contenuto: distingue la *fedeltà* (quanto lo student concorda con il teacher, misurata ad esempio come accordo sulla classe più probabile) dalla *generalizzazione*; mostra che le due possono divergere e che lo student spesso non riproduce fedelmente il teacher.

## W

**[Wiedemann e Heyer, 2021]**  
Wiedemann, G., Heyer, G. (2021). *Multi-Modal Page Stream Segmentation with Convolutional Neural Networks*. Language Resources and Evaluation, 55(1), pp. 127–150.  
DOI: https://doi.org/10.1007/s10579-019-09476-2  
Tipo: rivista · Citato in: cap. 1 (§1.1)  
Contenuto: definisce la *page stream segmentation*, cioè la separazione automatica di un flusso di pagine scansionate in documenti coerenti, e la affronta combinando immagine e testo OCR.

## X

**[Xu et al., 2024]**  
Xu, X., Li, M., Tao, C., Shen, T., Cheng, R., Li, J., Xu, C., Tao, D., Zhou, T. (2024). *A Survey on Knowledge Distillation of Large Language Models*. arXiv:2402.13116.  
Link: https://arxiv.org/abs/2402.13116  
Tipo: preprint (rassegna) · Citato in: cap. 1 (§1.3)  
Contenuto: distingue distillazione *white-box* (accesso a probabilità e rappresentazioni del teacher) e *black-box* (solo output del teacher, tipico degli LLM via API); indica il fine-tuning supervisionato sulle risposte del teacher come il metodo più semplice ed efficace nel caso black-box.
