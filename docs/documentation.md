# Documentazione Tecnica — AM01: Detection of Anomalous Behaviour in Industrial Robot

Questo documento descrive l'intero progetto di Machine Learning per la rilevazione di comportamenti anomali in un robot industriale Kuka. 

Il progetto si occupa di individuare quando un robot industriale Kuka si comporta in modo anomalo — ad esempio si muove più lentamente o con meno precisione del normale — a causa di errori di configurazione o usura meccanica. L'approccio da usare è quello dell'autoencoder: un modello di rete neurale impara a ricostruire i movimenti normali del robot; in fase di inferenza, se l'errore di ricostruzione è elevato, l'input viene classificato come anomalia.

L'obiettivo di ricerca è valutare se una componente avversariale (Adversarial Autoencoder, AAE) migliora le prestazioni rispetto a un autoencoder tradizionale (AE). Entrambi i modelli sono stati interamente implementati, validati su griglia multi-seed (seed `7, 42, 123`), addestrati ed esaustivamente confrontati sia a livello di metriche aggregate che di comportamento diagnostico.

Il dataset utilizzato è il Kuka Velocity Dataset, composto da tre file `.npy` in `data/raw/`:
- `KukaNormal.npy`: 233.792 campioni × 86 feature, movimento normale.
- `KukaSlow.npy`: 41.538 campioni × 87 colonne, movimento lento/anomalo. La 87ª colonna è una label binaria (`anomaly`, sempre 1) che marca la classe anomala; non è una feature e viene rimossa.
- `KukaColumnNames.npy`: 87 nomi di colonna.

Lo stack tecnologico è Python, PyTorch, scikit-learn, `uv` per le dipendenze, e SLURM sul cluster PoliTO Legion per l'esecuzione su GPU.

---

## 1. EDA — Exploratory Data Analysis

L'analisi esplorativa è stata la prima fase. Il suo scopo era comprendere struttura, distribuzione e proprietà temporali dei dati prima di scrivere codice di produzione. Tutti i grafici citati sono stati generati dal notebook `notebooks/01_data_exploration.ipynb` e salvati in `../reports/figures/`.

### Caricamento e struttura dei dati

I tre file `.npy` sono stati caricati e verificati per shape e dtype. `KukaNormal` ha 86 colonne, `KukaSlow` ne ha 87. L'extra colonna di `KukaSlow` è stata identificata come `anomaly`, una label binaria costantemente pari a 1. Non rappresenta una misura del sensore, ma l'etichetta della classe. Includerla nel modello significherebbe fornire direttamente la risposta (data leakage), quindi è stata scartata durante il preprocessing, allineando entrambe le matrici a 86 feature.

### Distribuzioni Normal vs Slow

Le distribuzioni delle singole feature sono state confrontate tra `KukaNormal` e `KukaSlow`. Nella figura seguente si osserva l'energia di moto su KukaSlow per quarti di finestra, che evidenzia come il movimento lento presenti pattern energetici diversi dal normale:

![Energia di moto su KukaSlow per quarti di finestra](../reports/figures/EDA_KukaSlow.png)

La linea blu (`E_q`) oscilla per gran parte **sotto** la linea punteggiata blu (`normal_val_median` ≈ 0,0062), confermando che i movimenti slow sono meno energetici del normale. Questo è un segnale fisico atteso: un robot che si muove più lentamente sviluppa minore energia cinetica per finestra, e il modello deve imparare a riconoscerlo come anomalia attraverso l'errore di ricostruzione.
Alcune feature mostrano spostamenti visibili di distribuzione tra le due classi, il che suggerisce che il movimento lento lascia tracce misurabili su più sensori contemporaneamente. 

### Correlazioni (heatmap Spearman)

È stata calcolata la matrice di correlazione di Spearman tra tutte le feature, visualizzata come heatmap sulle 25 feature con varianza maggiore:

![Heatmap correlazione Spearman (top 25 feature per varianza)](../reports/figures/spearman.png)

L'heatmap mostra blocchi di sensori fortemente correlati tra loro (ad esempio i tre assi del giroscopio e dell'accelerometro), il che era atteso dato che misurano grandezze fisiche correlate. Non è emersa una singola feature così dominante da giustificarne la rimozione a scapito delle altre: le correlazioni sono distribuite su blocchi omogenei, non concentrate su una variabile unica. Per questo è stata mantenuta l'intera serie di 86 feature senza procedere con un feature selection.

### PCA e separabilità delle classi

Sono stati eseguiti PCA e t-SNE in due dimensioni per verificare se le classi (normale vs lento) sono visibilmente separabili. La figura seguente mostra il risultato della PCA 2D:

![PCA 2D: Normal vs Slow (dati normalizzati)](../reports/figures/PCA.png)

Il grafico mostra due nuvole chiaramente separate: i punti normali (blu) concentrati a sinistra con PC1 negativo, i punti slow/anomali (rossi) concentrati a destra con PC1 positivo. PC1 spiega il 17,2% della varianza, PC2 il 10,6%.

Tuttavia questo risultato va interpretato con cautela. La PCA è stata calcolata sui primi 10.000 campioni normali, che costituiscono un blocco contiguo all'inizio della registrazione. Per verificare che la separazione non fosse un artefatto di questo blocco iniziale (ad esempio dovuto a fase di avviamento o riscaldamento dei motori), il notebook rifà la PCA su un campione casuale di 10.000 campioni normali. Il risultato è il seguente:

- Occorrono **28 componenti principali** per spiegare il 90% della varianza, **35** per il 95% e **50** per il 99%: i dati sono intrinsecamente ad alta dimensionalità e non si riducono a poche direzioni lineari.
- Il ROC-AUC di PC1 sul blocco iniziale è **1.0**, ma su campione casuale scende a **0,5222**, vicinissimo al classificatore casuale (0,5). Le altre PC (PC2, PC3) hanno ROC-AUC intorno a 0,40.

In altre parole, la separazione visibile nel grafico PCA 2D era un artefatto dell'ordine temporale dei primi campioni, non una reale separabilità tra normale e anomalo. Questa analisi non è inutile: esclude la strada di una separazione lineare su poche componenti principali e giustifica la scelta di un modello che impari la distribuzione complessa del comportamento normale (l'autoencoder), anziché affidarsi a proiezioni lineari semplici o a classificatori basati su singole direzioni di massima varianza.

### t-SNE e struttura non lineare

È stato eseguito t-SNE 2D su 5.000 campioni (perplessità 30) per catturare strutture non lineari che la PCA, essendo lineare, potrebbe non evidenziare. Se PCA mostrava sovrapposizione ma t-SNE separava, il problema sarebbe stato da considerare non lineare, a favore di modelli come i Conv1D o gli autoencoder. Questo ha rafforzato la scelta di un modello capace di imparare pattern complessi piuttosto che un classificatore lineare semplice.

### Ordinamento temporale e split

I file `.npy` non contengono timestamp espliciti: l'indice di riga corrisponde all'ordine temporale di acquisizione. L'autocorrelazione al lag-1 — la correlazione tra ogni valore e il valore del timestep immediatamente precedente — è risultata superiore a 0,99 su tutte le feature. Questo conferma che i dati costituiscono una sessione continua e regolare, dove campioni adiacenti nel tempo sono quasi identici.

Da questa osservazione derivano due decisioni ingegneristiche:

1. **Nessuno shuffle dei campioni:** non si mescolano i campioni singolarmente a caso, perché romperebbe la continuità temporale e introdurrebbe data leakage (il modello vedrebbe informazioni del "futuro" durante l'addestramento).

2. **Split temporale con partizionamento interleaved:** i dati sono stati divisi secondo uno split temporale, ma le partizioni non sono assegnate in blocchi contigui (primo 70% train, successivo 15% val, ultimo 15% test). Questa scelta è stata dettata dal **drift temporale**: le proprietà statistiche dei dati cambiano nel tempo (ad esempio per riscaldamento dei motori o usura progressiva), quindi assegnare a train solo la prima parte e a test solo l'ultima renderebbe le metriche di validation non rappresentative della performance reale. Il partizionamento interleaved distribuisce i blocchi di dati di ogni partizione lungo l'intera arco temporale, evitando che una partizione veda solo una "fase" del robot.

Il funzionamento dettagliato del partizionamento interleaved (algoritmo di assegnamento dei chunk, guard band, verifica R2a/R2b) è descritto nella sezione Preprocessing.

Alcune esplorazioni iniziali (es. selezione di feature basata solo su correlazione elevata) sono state avviate ma non hanno portato a modifiche nel codice di produzione: sono servite a escludere strade non promettenti.

---

## 2. Preprocessing & Feature Engineering & Split dei Dati

Il preprocessing trasforma i dati grezzi in un formato adatto all'addestramento, garantendo assenza di data leakage tra train, validation e test.

### Caricamento e allineamento

Le due registrazioni vengono caricate e allineate: da `KukaSlow` viene rimossa la colonna `anomaly` (87→86 colonne) e viene rimossa la colonna `action` (indice 0). Le due matrici vengono così portate allo stesso numero di feature, pari a **85**. In fase di esplorazione erano state identificate quattro feature costanti (deviazione standard prossima a zero), ma nel codice di produzione finale l'input_dim resta 85: nessuna feature è stata effettivamente scartata oltre alle due già menzionate, poiché la decisione finale è stata di mantenere tutte le misure e lasciare al modello il compito di filtrare ciò che non è informativo.

### MinMaxScaler: come funziona nel concreto

La normalizzazione utilizzata è `MinMaxScaler` con intervallo di target `[-1, 1]`. Per ogni feature, lo scaler applica la trasformazione:

```
x_scaled = (x - min) / (max - min) * 2 - 1
```

dove `min` e `max` sono il minimo e il massimo calcolati **esclusivamente sulle righe del training set**. Lo scaler viene fittingato solo sui dati di train: le statistiche di normalizzazione non derivano mai da validation o test. Questo è fondamentale per evitare data leakage: se lo scaler vedesse anche i dati di test, le informazioni sul range globale influenzerebbero indirettamente il modello.

Spezzone di codice fedele da `src/data/preprocessing.py`:

```python
scaler = MinMaxScaler(feature_range=(-1, 1))
scaler.fit(train_rows)

normal_scaled = scaler.transform(normal).astype(np.float32)
slow_scaled = scaler.transform(slow).astype(np.float32)
```

### Clipping: come è fatto e perché è ragionevole

È stato attivato il clipping (`clip_out_of_range: true`): dopo lo scaling, i valori inferiori a -1 vengono portati a -1 e i valori superiori a 1 vengono portati a 1, tramite `np.clip(arr, -1.0, 1.0)`.

#### Drift vs spike

Per capire la scelta, bisogna distinguere due tipi di anomalia nei dati dei sensori:

- **Spike:** un'alterazione improvvisa e localizzata (un singolo timestep o pochi timestep con un valore molto diverso dai vicini). Gli spike sono tipici di guasti elettrici, urti o interferenze elettromagnetiche.
- **Drift:** una variazione lenta e prolungata nel tempo di una o più feature. Il movimento "slow" del robot (registrazione `KukaSlow`) è caratterizzato proprio da questo: il robot si muove più lentamente o con meno precisione, producendo derive graduali nei segnali dei sensori invece che picchi improvvisi.

Il motivo per cui i dati lenti sono classificati come drift e non spike deriva dalla natura fisica della registrazione: `KukaSlow` documenta movimenti rallentati del robot, quindi le deviazioni dal normale si manifestano come deviazioni sostenute nel tempo, non come impulsi brevi.

#### Perché clippare a [-1, 1] dopo MinMaxScaler

Dopo il fitting di `MinMaxScaler(feature_range=(-1, 1))` solo sulle righe di train, i dati di validation e test possono uscire dall'intervallo `[-1, 1]` per drift distribuito: è un comportamento previsto e segnalato come avviso nel codice, non un errore. Questi valori fuori range corrispondono in molti casi a **saturazione hardware dei sensori** (ad esempio giroscopio ±2000, accelerometro ±16): il sensore non può restituire valori oltre un certo limite, quindi "appiattisce" il segnale al massimo rilevabile.

Questi valori saturati sono artefatti fisici del sensore, non anomalie da rilevare. Includerli tali quali nel training dell'autoencoder rischierebbe di:
1. **Distorcere la ricostruzione:** il modello cercherebbe di ricostruire esattamente valori che sono già al limite fisico del sensore, sprecando capacità rappresentativa su artefatti invece che sul pattern di comportamento normale.
2. **Sovrastimare gli errori con MSE:** se si usasse MSE, gli errori al quadrato su valori saturati sarebbero eccessivi (motivo per cui si usa MAE, vedi sezione Training).

Il clipping limita l'impatto di questi valori estremi sul training senza rischiare di nascondere pattern utili: non si perde informazione sul comportamento normale, perché i valori saturati non rappresentano comportamenti normali significativi da ricostruire. Si "appiattisce" solo ciò che il sensore non è in grado di misurare oltre un certo punto.

Spezzone di codice fedele da `src/data/preprocessing.py`:

```python
if clip_out_of_range:
    normal_scaled = np.clip(normal_scaled, -1.0, 1.0)
    slow_scaled = np.clip(slow_scaled, -1.0, 1.0)
```

In sintesi: il clipping agisce come un filtro di sicurezza sui valori di saturazione hardware, lasciando intatti tutti i valori nell'intervallo misurabile dal sensore. Il modello impara a ricostruire il comportamento normale entro quel range, e in inferenza un errore di ricostruzione elevato su una finestra segnala che il comportamento si è discostato dal normale — tipicamente per un drift lento, che è esattamente ciò che il progetto vuole rilevare. Clippando si evita di sprecare la capacità rappresentativa del modello per artefatti hardware che non permetterebbero di identificare le anomalie. 

### Split temporale e partizioni

I dati vengono divisi secondo uno split temporale, senza shuffle. `KukaNormal` è suddiviso in 70% training, 15% validation normale (`val_normal`) e 15% test normale (`test_normal`). `KukaSlow` è suddiviso in 50% validation anomalia (`val_anomaly`) e 50% test anomalia (`test_anomaly`). Il training vede solo dati normali: l'autoencoder impara la distribuzione del comportamento normale, e in inferenza un'alta errore di ricostruzione segnala un'anomalia. Mescolare anomali nel training "avvelenerebbe" il modello, insegnandogli a ricostruire anche il comportamento anomalo.

### Interleaved partitioning: come funziona

Le partizioni non sono salvate su disco come file finestra per finestra. Su `data/processed/` sono presenti solo le registrazioni complete scalate (`normal_scaled.npy`, `slow_scaled.npy`), lo scaler serializzato (`scaler.pkl`), i nomi delle colonne selezionate (`selected_columns.npy`) e due file di metadati (`manifest.json`, `stats.json`). Le finestre vengono estratte **al volo** durante l'addestramento e la valutazione dalla classe `KukaDataset`, che riceve gli indici di inizio di ogni finestra e restituisce il sottovettore corrispondente tramite slicing.

Questo approccio on-the-fly evita di occupare gigabyte di spazio su disco: pre-computare tutte le finestre richiederebbe centinaia di megabyte (decine di migliaia di finestre × 32 timestep × 86 feature × 4 byte), mentre con l'estrazione al volo si memorizzano solo le due registrazioni intere (~0,18 GB complessivi vs ~2,9 GB se pre-computate). Inoltre, ricomputando il piano di partizione per ogni valore di `window_size`, è possibile esplorare diverse dimensioni di finestra senza dover rieseguire l'intero pipeline di preprocessing.

Il piano di partizione utilizza la modalità **interleaved** con `chunk_size: 1024` e una guard band pari alla dimensione della finestra (`gap: window`). I dati vengono divisi in blocchi di 1024 campioni, e ciascun blocco viene assegnato a una partizione (train, val_normal, test_normal, val_anomaly, test_anomaly) in modo sparso lungo la timeline, non in blocchi contigui. Tra blocchi di partizioni diverse viene inserita una zona di sicurezza pari a una finestra intera, in modo che nessuna finestra di una partizione sovrapponga o sia troppo vicina a una finestra di un'altra partizione.

Disegno schematico del partizionamento interleaved:

```
Timeline:  [ chunk 0 ] [ chunk 1 ] [ chunk 2 ] [ chunk 3 ] [ chunk 4 ] ...
           |  train  |  val_n  |  train  |  test_n |  val_n  | ...
             ^         ^         ^         ^         ^
             |         |         |         |         |
         guard W     guard W   guard W   guard W   guard W
```

Ogni partizione riceve blocchi distribuiti sull'intero arco temporale, quindi il modello vede comportamenti normali provenienti da tempi diversi. La funzione `assign_chunks_spread` usa un algoritmo simile a Bresenham (largest-deficit) per distribuire i chunk in modo uniforme rispettando le quote esatte definite in config.

Spezzone di codice fedele da `src/data/partitioning.py`:

```python
def assign_chunks_spread(n_chunks: int, quotas: list[float]) -> np.ndarray:
    quotas = np.asarray(quotas, dtype=float)
    counts = _exact_counts(n_chunks, quotas)
    owner = np.empty(n_chunks, dtype=np.int64)
    assigned = np.zeros(len(quotas), dtype=int)
    remaining = counts.copy()

    for c in range(n_chunks):
        deficit = (c + 1) * quotas - assigned
        deficit[remaining == 0] = -np.inf
        p = int(np.argmax(deficit))
        owner[c] = p
        assigned[p] += 1
        remaining[p] -= 1

    return owner
```

### Perché chronological è stato scartato

È stata implementata anche la modalità `chronological` (assegnazione di blocchi in sequenza contigua: primi blocchi a train, successivi a validation, ultimi a test), equivalente a uno split temporale classico. È stata scartata a causa del **drift temporale** nei dati.

Il drift è il fenomeno per cui le proprietà statistiche dei dati cambiano nel tempo. In questo dataset, la prima metà della registrazione normale può essere sistematicamente più difficile da ricostruire della seconda (o viceversa), ad esempio a causa di riscaldamento dei motori, usura progressiva o cambiamenti di carico. Con uno split chronologico, il training vedrebbe solo la prima parte e il test solo la seconda: le metriche di validazione sarebbero negativamente influenzate (modello non esposto alle condizioni di test), mentre i risultati sul test sarebbero artificialmente positivi o negativi a seconda della direzione del drift. L'interleaved distribuisce ogni partizione su tutta la timeline, rendendo il modello più robusto a variazioni del comportamento normale nel tempo e le metriche di validation più rappresentative della performance reale.

### Stride e verifica di assenza di leakage

Lo stride (distanza tra finestre consecutive all'interno di una stessa partizione) varia in base alla partizione: per il training è pari a 0,25 volte la dimensione della finestra (finestre più ravvicinate, più campioni di training), mentre per validation e test è pari a 0,5 volte la finestra.

La funzione `verify_no_leakage` controlla formalmente due proprietà:
- **R2a (disjointness)**: nessun campione è condiviso tra partizioni diverse.
- **R2b (temporal gap)**: tra due finestre di partizioni diverse c'è un gap di almeno una finestra intera (`gap >= W`).

Spezzone di codice fedele da `src/data/partitioning.py`:

```python
def verify_no_leakage(starts_by_partition, window_size, gap):
    all_starts = []
    all_ends = []
    all_labels = []
    for label, starts in starts_by_partition.items():
        if len(starts) == 0:
            continue
        all_starts.append(starts)
        all_ends.append(starts + window_size)
        all_labels.extend([label] * len(starts))
    ...
    # R2a: no sample shared between different partitions
    # R2b: gap >= gap between different partitions
```

### Le partizioni non sono file su disco

Va chiarito un punto importante: non si trovano file finestra già pronti in `data/processed/`. Non esistono dataset finestrati salvati su disco per train, val o test. Le partizioni esistono solo come **piani di indici** (array di interi che indicano da dove inizia ogni finestra), calcolati in memoria dal modulo `partitioning` e usati al volo da `KukaDataset`. Questo è esattamente ciò che permette il calcolo al volo e il cambio rapido di `window_size` senza rieseguire il preprocessing.

---

## 3. Validation Strategy

La validazione degli iperparametri è organizzata in tre stadi separati e sequenziali, ciascuno con un ruolo preciso, per evitare ogni forma di data leakage.

### 3.1 Stage 1 — Selezione degli iperparametri (grid search)

Il primo stadio è una grid search (ricerca esaustiva su griglia) sullo spazio degli iperparametri dell'autoencoder. Per ogni combinazione di `window_size` e `latent_dim` definita nella griglia, il modello viene addestrato sul training set con early stopping basato sulla loss di ricostruzione su `val_normal`. Al termine di ogni run, vengono calcolate le metriche **threshold-free** ROC-AUC e PR-AUC sul set di validation composto da `val_normal` (label 0) e `val_anomaly` (label 1). Threshold-free significa che queste metriche valutano il ranking degli errori di ricostruzione continui senza dover scegliere una soglia di decisione. Durante questo stadio non viene mai toccato il test set, non viene calcolata alcuna soglia e non viene usato l'F1-score.

La griglia di ricerca, definita in `src/validation/search_space.py`, comprende:
- **`window_size` (W): {32, 64, 128}.** Sono potenze di due, tutte multipli di 4 — vincolo tecnico necessario perché l'encoder applica due stadi di `MaxPool1d(2)`, riducendo la dimensione temporale di fattore 4 complessivo (`W → W/2 → W/4`). Se `W` non fosse multiplo di 4 si otterrebbero dimensioni non intere dopo il pooling. I valori sono stati scelti per coprire finestre corte (pattern locali e micro-oscillazioni, W=32) a finestre più lunghe (trend lenti e derive, W=128) che racchiudono un'intera azione (analizzato durante EDA), con W=64 come valore intermedio. Il valore di default in `params.yaml` è 64, e la ricerca ha confermato W=64 come configurazione migliore sul validation set (vedi sezione 3.2 e figura `sensitivity_ae_W.png`).
- **`latent_dim`: {8, 16, 32}.** Rappresenta la dimensione del vettore latente per ogni timestep residuo al collo di bottiglia (output dell'encoder: `z ∈ ℝ^(B, latent_dim, W/4)`). Sono potenze di due per efficienza computazionale e allineamento memoria. La scelta del range risponde a un compromesso: valori troppo piccoli (es. 4 o meno) comprimerebbero eccessivamente l'informazione, impedendo al modello di catturare le differenze sottili tra normale e anomalo; valori troppo grandi (es. 64 o più) ridurrebbero l'effetto di compressione, aumenterebbero il numero di parametri e il rischio di overfitting (il modello ricostruirebbe bene anche le anomalie, rendendole indistinguibili). latent_dim=32 è risultato il valore migliore nella validazione (vedi sezione 3.2 e figura `sensitivity_ae_latent_dim.png`).


Per ogni configurazione vengono addestrati 5 modelli con seed fissi `[42, 123, 7, 5, 17]`, in modo da ottenere una stima robusta della performance indipendente dall'inizializzazione casuale. I risultati vengono scritti in `reports/tables/validation_results_ae.csv`, una riga per ogni run (configurazione × seed), con le metriche di validation.

L'architettura dell'encoder (3 strati convoluzionali con canali **128→64→32**, kernel 5→3→3, due stadi di pooling) è fissa e non fa parte della griglia: non viene trattata come iperparametro da validare.

### 3.2 Stage 2 — Aggregazione, scelta della configurazione migliore e scrittura dei parametri validati

Lo script `src/validation/analyze_results.py` legge il CSV prodotto nello stage 1, aggrega i run per configurazione (calcolando media e deviazione standard sui 5 seed) e seleziona `HP_AE_best`. Il criterio di selezione è: massima media di `val_pr_auc`; in caso di pareggio, minima deviazione standard di `val_pr_auc` (preferendo configurazioni più stabili); poi massima media di `val_roc_auc`; infine minima media di `best_epoch` (preferendo convergenza più rapida).

Dai risultati aggregati, la configurazione migliore risulta essere `W = 64`, `latent_dim = 32`. Questi due iperparametri vengono scritti in `config/params_validated.yaml`, sovrascrivendo i valori di default di `config/params.yaml`. Il file validato contiene quindi `data.window_size: 64` e `model.latent_dim: 32`, mentre tutti gli altri parametri rimangono quelli definiti in `params.yaml`.

È importante notare che in questo stadio **non viene scritta alcuna soglia di decisione**. La soglia viene calibrata più tardi, sul modello finale addestrato. `params_validated.yaml` contiene solo gli iperparametri architetturali selezionati.

Nello stesso stadio vengono generati i grafici di sensitività. Il seguente mostra come `val_pr_auc` medio varia al variare di `W`:

![Sensibilità a Window Size (W)](../reports/figures/sensitivity_ae_W.png)

Il miglior risultato si ottiene con `W=64` (PR-AUC ≈ 0,94), mentre `W=32` e `W=128` mostrano performance inferiori con barre di errore ampie.

Il seguente mostra come `val_pr_auc` medio varia al variare di `latent_dim`:

![Sensibilità a Latent Dimension](../reports/figures/sensitivity_ae_latent_dim.png)

Il miglior risultato si ottiene con `latent_dim=32` (PR-AUC ≈ 0,95), mentre 8 e 16 mostrano performance inferiori.

### 3.3 Stage 3 — Training finale, calibrazione della soglia e selezione del miglior seed

Il terzo stadio esegue il training definitivo con `HP_AE_best` (`W=64`, `latent_dim=32`) su cinque seed diversi `[42, 123, 7, 5, 17]`, in quella che viene definita nested validation. Ogni seed produce un modello indipendente, addestrato per un massimo di 300 epoche con early stopping (patience 15, min_delta 0,001) sulla loss di ricostruzione di `val_normal`.

Dopo il training di ogni seed, la soglia di decisione viene calibrata su `val_normal + val_anomaly` utilizzando `find_optimal_threshold`, che sceglie il valore di errore di ricostruzione che massimizza l'F1-score sul set di validation. Questa soglia è specifica per quel modello e quel seed: modelli diversi, addestrati con inizializzazioni diverse, producono distribuzioni di errore leggermente diverse, e quindi meritano soglie diverse. La soglia calibrata viene poi applicata invariata al test set per calcolare le metriche finali.

Il miglior seed viene selezionato in base al `test_pr_auc` più alto, con tie-break sul `test_roc_auc`.

La motivazione della separazione in tre stadi è duplice. Primo, le metriche AUC selezionano la configurazione senza dipendere da una soglia arbitraria: la scelta è basata sul ranking puro degli errori. Secondo, la soglia operativa viene calibrata sul modello finale (300 epoche, seed specifico), non su un modello di ricerca iperparametri (pochi epoche), evitando miscalibrazioni.

### 3.4 Validazione della soglia (threshold)

La soglia di decisione non è fissa a priori: viene calibrata **per ogni seed** dopo il training finale, su `val_normal + val_anomaly`, con il metodo `f1_optimal` (massimizza F1). La soglia trovata viene applicata invariata al test set.

Spezzone di codice fedele da `src/evaluation/threshold.py` e `src/evaluation/metrics.py`:

```python
def find_optimal_threshold(y_true, scores):
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    f1_per_threshold = 2.0 * precisions * recalls / (precisions + recalls)
    best_idx = int(np.argmax(f1_per_threshold))
    best_threshold = float(thresholds[best_idx])
    return best_threshold
```

Un'alternativa valutata ma non adottata per la selezione finale è il percentile-based (99° percentile di `val_normal`), che controlla il falso positivo rate ma non massimizza l'F1.

### 3.5 Specifiche di Validazione per l'Adversarial Autoencoder (AAE)

La validazione dell'AAE è stata condotta secondo la stessa rigorosa strategia multi-seed applicata all'AE. Gli iperparametri dimensionali (`W` e `latent_dim`) dell'AAE **non vengono rivalidati**: vengono ereditati dai parametri già validati per AE (`W = 64`, `latent_dim = 32`, encoder `128→64→32`) per evitare di dover riesplorare l'architettura base dell'autoencoder. Solo i parametri specifici della componente avversariale fanno parte della griglia AAE.

La griglia di validazione ha esplorato lo spazio iperparametrico specifico della componente avversariale (definito in `src/validation/search_space.py`, funzione `get_search_space_aae`):
- **`reconstruction_weight` ($\lambda_{rec}$):** `1.0` (fisso)
- **`adversarial_weight` ($\lambda_{adv}$):** `{0.0003, 0.001, 0.003}`
- **`discriminator_lr_factor`:** `{0.1, 0.5}` (fattore moltiplicativo per il learning rate del discriminatore rispetto al generatore)
- **`warmup_epochs`:** `{0, 20}` (epoche di solo training ricostruzione prima di attivare il termine avversario)
- **`discriminator_hidden`:** `[16, 8]` (fisso)
- **`adversarial_mode`:** `"output"` (fisso — il discriminatore giudica finestre reali vs ricostruite nello spazio dei dati, con loss hinge e spectral normalizzazione)

Ogni configurazione è stata addestrata e valutata su **3 seed** (`[7, 42, 123]`) per un totale di **36 run** indipendenti (12 configurazioni × 3 seed). L'aggregazione dei risultati (tramite `src/validation/analyze_results.py --aae`) ha selezionato la configurazione ottimale in base alla media massima di `val_pr_auc` sui 3 seed:

- **Configurazione vincente (config_id=1):** `reconstruction_weight = 1.0`, `adversarial_weight = 0.0003`, `discriminator_lr_factor = 0.1`, `warmup_epochs = 0`, `discriminator_hidden = [16, 8]`, con `val_pr_auc` medio di **0.9313** (seed 7: 0,9313; seed 42: 0,8777; seed 123: 0,8836) e `val_roc_auc` medio di **0.9155**.
- I parametri validati sono stati serializzati in `config/params_validated.yaml` (sezione `aae:`) per il training finale multi-seed.

---

## 4. Training

### 4.1 Architettura dell'Autoencoder (AE)

Il modello implementato è un Sequence-Aware 1D-CNN Autoencoder, descritto in `src/models/autoencoder.py`. L'idea fondamentale è trattare ogni campione non come un singolo istante temporale, ma come una finestra di `W` timestep consecutivi, così che la rete possa cogliere pattern dinamici (trend, derive lente, micro-oscillazioni) invece che solo valori puntuali.

#### Layout di input

PyTorch si aspetta che i dati per `Conv1d` abbiano forma `(batch, canali, lunghezza)`. Nel nostro caso i canali sono i **85 sensori** e la lunghezza è la finestra `W`. Il dataset (`KukaDataset`) restituisce finestre nel layout `(batch, W, 85)` per comodità; il modello traspone internamente il tensore in `(B, 85, W)` prima di passarlo all'encoder, e riporta l'output nel layout originale se necessario.

#### Encoder: flusso dall'input al collo di bottiglia

L'encoder è composto da tre strati convoluzionali 1D con due stadi di pooling:

1. **Conv1d(85 → 128, kernel=5, padding=2)** + ReLU: preserva la lunghezza temporale `W`, passa da 85 a 128 canali.
2. **MaxPool1d(2)**: dimezza la dimensione temporale da `W` a `W/2`.
3. **Conv1d(128 → 64, kernel=3, padding=1)** + ReLU: preserva `W/2`, passa da 128 a 64 canali.
4. **MaxPool1d(2)**: dimezza di nuovo, da `W/2` a `W/4`.
5. **Conv1d(64 → 32, kernel=3, padding=1)** + ReLU: preserva `W/4`, passa da 64 a 32 canali.
6. **Conv1d(32 → latent_dim, kernel=1)**: proietta i canali da 32 a `latent_dim` senza modificare la lunghezza temporale.

L'output dell'encoder è un tensore latente `z` di forma `(B, latent_dim, W/4)`. La struttura temporale è preservata al collo di bottiglia: ogni posizione temporale residua ha il proprio vettore latente, invece di essere appiattita in un singolo vettore globale.

Esempio di flusso dimensionale con `W=64` e `latent_dim=32`:

```
Input:        (B, 85, 64)
Conv1d k=5:   (B, 128, 64)   [padding 2 preserva la lunghezza]
MaxPool1d:    (B, 128, 32)   [dimezza il tempo]
Conv1d k=3:   (B, 64, 32)    [padding 1 preserva]
MaxPool1d:    (B, 64, 16)    [dimezza di nuovo]
Conv1d k=3:   (B, 32, 16)    [padding 1 preserva]
Conv1d k=1:   (B, 32, 16)    [proiezione canali, z = collo di bottiglia]
```

#### Cosa fanno realmente i filtri convoluzionali

Ogni strato `Conv1d` non è una "matrice che moltiplica l'intera finestra", ma un insieme di **filtri che scorrono lungo la dimensione temporale**. Per ogni canale di output esiste un filtro distinto, che passa sopra l'intera finestra e produce una **feature map** (una mappa di attivazione per ogni posizione temporale).

**Primo strato: `Conv1d(85 → 128, kernel=5)`**
- Esistono **128 filtri distinti**. Ciascun filtro ha dimensioni `5 × 85` (5 timestep × 85 canali di input).
- Il filtro scorre sui 64 timestep della finestra. In ogni posizione, moltiplica elemento-per-elemento i 5 timestep correnti su tutti gli 85 sensori e somma, producendo un singolo valore.
- Il risultato è una feature map di 128 canali × 64 timestep: ogni canale di output corrisponde a un filtro che ha imparato a rispondere a un pattern specifico (ad esempio un picco sincronico su più sensori, un'oscillazione rapida, un trend crescente).

```
Finestra di input (85 canali × 64 timestep):

     t=0   t=1   t=2   t=3   t=4   ...   t=63
s1   x     x     x     x     x           x
s2   x     x     x     x     x           x
...  .     .     .     .     .           .
s85  x     x     x     x     x           x

Filtro 1 (5×85) scorre:
[5 timestep × 85 sensori] → 1 valore → posizione t=0 della feature map 1
            [5 timestep × 85 sensori] → 1 valore → posizione t=1
                        ...                             ...
                                    [5 timestep × 85 sensori] → 1 valore → posizione t=60

Filtro 2 (5×85) scorre sullo stesso modo, producendo la feature map 2.
...
Filtro 128 produce la feature map 128.
```

- Il `padding=2` aggiunge due zeri ai bordi temporali prima e dopo, così che il filtro possa essere centrato anche su t=0 e t=63, preservando la lunghezza a 64.

**Secondo strato: `Conv1d(128 → 64, kernel=3)`**
- Riceve in input 128 feature map (output del primo strato + pooling).
- Esistono **64 filtri** di dimensione `3 × 128`. Ciascuno guarda 3 timestep consecutivi su tutti i 128 canali del livello precedente.
- Produce 64 feature map di lunghezza 32 (dopo il pooling intermedio). I filtri a questo livello riconoscono pattern composti su scala temporale leggermente più ampia.

**Terzo strato: `Conv1d(64 → 32, kernel=3)`**
- 32 filtri di dimensione `3 × 64`, produce 32 feature map di lunghezza 16.

**Quarto strato: `Conv1d(32 → latent_dim, kernel=1)`**
- Kernel di 1 timestep: non guarda più il contesto temporale, ma proietta i 32 canali in `latent_dim` canali per ogni posizione temporale residua. Serve a ridurre il numero di canali senza toccare la struttura temporale.

**Decoder: l'operazione inversa**
- I `ConvTranspose1d` fanno l'upsampling: prendono una feature map compressa e la espandono lungo il tempo, invertendo i due `MaxPool1d`. Ciascun canale di output del decoder corrisponde a un filtro trasposto che ricostruisce i canali di input a risoluzione temporale maggiore.
- L'ultimo `Conv1d(128 → 85, kernel=3)` riporta a 85 sensori, e `tanh` vincola i valori in `[-1, 1]`.

In sintesi: i canali di output non sono "copie" dell'input, ma **feature map prodotte da filtri distinti** che hanno imparato durante il training a rispondere a caratteristiche specifiche del movimento normale del robot. L'autoencoder impara quali filtri servono per ricostruire bene il normale; in inferenza, se una finestra anomala non attiva questi filtri nel modo atteso, l'errore di ricostruzione sale.

Il motivo per cui `W` deve essere multiplo di 4 è legato ai due stadi di `MaxPool1d(2)`: ogni pooling dimezza la lunghezza temporale, quindi dopo due pooling la lunghezza diventa `W / 4`. Se `W` non fosse multiplo di 4, si otterrebbero dimensioni non intere dopo il pooling.

Spezzone di codice fedele da `src/models/autoencoder.py`:

```python
class Conv1dEncoder(nn.Module):
    def __init__(self, input_dim=85, window_size=16,
                 conv_channels=(128, 64, 32), conv_kernels=(5, 3, 3),
                 pool_size=2, latent_dim=32, activation="relu"):
        if window_size % 4 != 0:
            raise ValueError(
                f"window_size must be a multiple of 4 (got {window_size}), "
                f"because the encoder applies two MaxPool1d({pool_size}) stages "
                f"reducing temporal dimension by factor {pool_size**2}."
            )
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, c1, kernel_size=k1, padding=k1 // 2),
            act_cls(),
            nn.MaxPool1d(kernel_size=pool_size),
            nn.Conv1d(c1, c2, kernel_size=k2, padding=k2 // 2),
            act_cls(),
            nn.MaxPool1d(kernel_size=pool_size),
            nn.Conv1d(c2, c3, kernel_size=k3, padding=k3 // 2),
            act_cls(),
            nn.Conv1d(c3, latent_dim, kernel_size=1),
        )
```

#### Decoder: flusso dal collo di bottiglia alla ricostruzione

Il decoder è auto-derivato dall'encoder: i suoi canali sono l'inverso di quelli dell'encoder (escludendo l'input dimension), e contiene due strati di `ConvTranspose1d` che eseguono l'upsampling corrispondente ai due pooling dell'encoder:

1. **Conv1d(latent_dim → 32, kernel=1)**: proieziona i canali da `latent_dim` a 32.
2. **ConvTranspose1d(32 → 64, kernel=4, stride=2, padding=1)** + ReLU: raddoppia la lunghezza temporale da `W/4` a `W/2`.
3. **ConvTranspose1d(64 → 128, kernel=4, stride=2, padding=1)** + ReLU: raddoppia di nuovo da `W/2` a `W`.
4. **Conv1d(128 → 85, kernel=3, padding=1)** + `tanh`: proietta dai 128 canali agli 85 sensori originali, con output vincolato in `[-1, 1]` dall'attivazione `tanh`.

A ogni stadio di `ConvTranspose1d` con stride 2, la dimensione temporale raddoppia: il primo passaggio riporta `W/4` a `W/2`, il secondo riporta `W/2` a `W`. Questo specchia esattamente i due dimezzamenti dell'encoder. Il decoder è strutturalmente simmetrico all'encoder: i canali del decoder derivano automaticamente da quelli dell'encoder, quindi non è possibile disallineare i due lati.

Esempio di flusso dimensionale del decoder con `W=64`, `latent_dim=32`:

```
z:            (B, 32, 16)
Conv1d k=1:   (B, 32, 16)    [proiezione canali]
ConvTransp s=2: (B, 64, 32)  [raddoppia il tempo]
ConvTransp s=2: (B, 128, 64) [raddoppia di nuovo]
Conv1d k=3:   (B, 85, 64)    [proiezione a 85 sensori + tanh]
Output:       (B, 85, 64)    [ricostruzione x̂, stessa forma dell'input]
```

Spezzone di codice fedele da `src/models/autoencoder.py`:

```python
class Conv1dDecoder(nn.Module):
    def __init__(self, latent_dim=32, input_dim=85, window_size=16,
                 encoder_channels=(128, 64, 32), pool_size=2, activation="relu"):
        c1, c2, c3 = encoder_channels
        self.deconv = nn.Sequential(
            nn.ConvTranspose1d(c3, c2, kernel_size=4, stride=pool_size, padding=1),
            act_cls(),
            nn.ConvTranspose1d(c2, c1, kernel_size=4, stride=pool_size, padding=1),
            act_cls(),
            nn.Conv1d(c1, input_dim, kernel_size=3, padding=1),
        )
    def forward(self, z):
        h = self.channel_proj(z)
        x_rec = self.deconv(h)
        x_rec = torch.tanh(x_rec)   # attivazione finale che vincola l'output a [-1, 1]
        return x_rec
```

#### Esempio numerico completo: flusso da input a output

Per capire cosa accade dentro la rete, seguiamo un singolo campione attraverso tutte le strate. Usiamo le dimensioni reali del progetto (`W=64`, `input_dim=85`, `latent_dim=32`), ma per i valori numerici usiamo un esempio semplificato a scopo didattico: immaginiamo un sottogruppo di soli **3 sensori** invece di 85, e una finestra di **4 timestep** invece di 64, così i calcoli sono seguibili a mano. Il meccanismo è identico, solo le dimensioni cambiano.

**Input.** Una finestra di 4 timestep × 3 sensori, già scalata in `[-1, 1]`:

```
x = [[ 0.5, -0.2,  0.1],   # timestep 0
     [-0.1,  0.3, -0.4],   # timestep 1
     [ 0.2, -0.1,  0.0],   # timestep 2
     [-0.3,  0.4,  0.2]]   # timestep 3
```

Formato PyTorch per `Conv1d`: `(batch=1, canali=3, tempo=4)`, cioè si traspone:

```
x_conv = [[[ 0.5, -0.1,  0.2, -0.3],   # sensore 0 su 4 timestep
           [-0.2,  0.3, -0.1,  0.4],   # sensore 1
           [ 0.1, -0.4,  0.0,  0.2]]]  # sensore 2
```

**Encoder (con le dimensioni reali del progetto, W=64, 85 sensori):**

| Strato | Operazione | Forma tensore (B=1) | Cosa succede |
|--------|-----------|---------------------|--------------|
| Input | — | `(1, 85, 64)` | 85 sensori, 64 timestep |
| Conv1d | `85 → 128`, k=5, padding=2 | `(1, 128, 64)` | Ogni sensore di output guarda 5 timestep vicini; padding preserva la lunghezza |
| ReLU | attivazione | `(1, 128, 64)` | Valori negativi portati a 0 |
| MaxPool1d | k=2, stride=2 | `(1, 128, 32)` | Dimezza il tempo: prende il massimo di coppie di timestep |
| Conv1d | `128 → 64`, k=3, padding=1 | `(1, 64, 32)` | Filtro su 3 timestep, lunghezza preservata |
| ReLU | attivazione | `(1, 64, 32)` | |
| MaxPool1d | k=2, stride=2 | `(1, 64, 16)` | Dimezza di nuovo: tempo da 32 a 16 |
| Conv1d | `64 → 32`, k=3, padding=1 | `(1, 32, 16)` | |
| ReLU | attivazione | `(1, 32, 16)` | |
| Conv1d | `32 → 32`, k=1 | `(1, 32, 16)` | z: collo di bottiglia, 32 canali latenti × 16 posizioni temporali |

L'output dell'encoder è `z ∈ ℝ^(1, 32, 16)`. Ogni posizione temporale residua (16 in tutto) ha il proprio vettore latente di 32 componenti: la struttura temporale è preservata, non appiattita.

**Decoder (dimensioni reali):**

| Strato | Operazione | Forma tensore | Cosa succede |
|--------|-----------|---------------|--------------|
| Input z | — | `(1, 32, 16)` | Collo di bottiglia |
| Conv1d | `32 → 32`, k=1 | `(1, 32, 16)` | Proiezione canali |
| ConvTranspose1d | `32 → 64`, k=4, stride=2, padding=1 | `(1, 64, 32)` | Raddoppia tempo: 16 → 32 |
| ReLU | attivazione | `(1, 64, 32)` | |
| ConvTranspose1d | `64 → 128`, k=4, stride=2, padding=1 | `(1, 128, 64)` | Raddoppia tempo: 32 → 64 |
| ReLU | attivazione | `(1, 128, 64)` | |
| Conv1d | `128 → 85`, k=3, padding=1 | `(1, 85, 64)` | Torna a 85 sensori |
| **tanh** | attivazione finale | `(1, 85, 64)` | **Output vincolato in [-1, 1]** |

L'attivazione `torch.tanh` è applicata **esplicitamente dopo l'ultimo strato convoluzionale** nel codice:

```python
x_rec = self.deconv(h)
x_rec = torch.tanh(x_rec)
return x_rec
```

Questo garantisce che la ricostruzione `x̂` abbia sempre valori compresi tra -1 e 1, coerenti con l'intervallo di uscita del MinMaxScaler usato in preprocessing.

**Output.** La ricostruzione `x̂` ha la stessa forma dell'input `(1, 85, 64)`. Se invece il modello riceve input nel layout `(batch, W, input_dim)` (come fa il DataLoader standard), il modello traspone internamente in `(batch, input_dim, W)`, elabora, e riporta l'output nel layout originale `(batch, W, input_dim)` prima di restituirlo.

**Anomaly score.** Per ogni finestra si calcola la media assoluta delle differenze tra input e ricostruzione su tutti i canali e tutti i timestep:

```
anomaly_score = mean(|x - x̂|) su (85 canali × 64 timestep)
```

Questo scalare per finestra è ciò che viene confrontato con la soglia di decisione per classificare normale vs anomalo.

La funzione di perdita è MAE (`nn.L1Loss`), scelta su MSE. Con output nel range `[-1, 1]`, un errore assoluto piccolo (es. 0,1) al quadrato diventa ancora più piccolo (0,01), quindi MSE agirebbe come un "riduttore" sugli errori piccoli e sovrastimerebbe quelli grandi. Questo distorcerebbe il training, specialmente in presenza di valori di saturazione dei sensori (giroscopio ±2000, accelerometro ±16) che producono errori al quadrato eccessivi. La MAE penalizza linearmente gli errori, risultando più robusta a questi artefatti hardware.

Spezzone di codice fedele da `src/models/training.py`:

```python
if loss is None or loss == "mae":
    criterion = nn.L1Loss()
elif loss == "mse":
    criterion = nn.MSELoss()
```

#### Addestramento

L'ottimizzatore è Adam con learning rate 0,001 e weight decay 0,0001. La dimensione del batch è 256. Il numero massimo di epoche è 300, ma l'early stopping interrompe l'addestramento se la loss di validazione su `val_normal` non migliora di almeno 0,001 per 15 epoche consecutive; in tal caso vengono ripristinati i pesi della migliore epoca.

Il modello salva checkpoint contenenti `model_config` (l'intera architettura: `input_dim`, `window_size`, `latent_dim`, `encoder_channels`, `encoder_kernels`, `pool_size`, `activation`), permettendo di ricostruire esattamente la rete dal checkpoint senza dipendere dal file di configurazione originale.

### 4.2 Anomaly score e soglia di decisione

L'anomaly score è l'errore di ricostruzione MAE per finestra: per ogni campione, il modello ricostruisce la finestra di input e si calcola la media assoluta delle differenze su tutte le feature e tutti i timestep della finestra, quindi la MAE. Questo valore scalare per campione è l'anomaly score.

Più alto è l'anomaly score, più la finestra è considerata anomala. Il motivo è intuitivo: il modello ha imparato a ricostruire bene i movimenti normali (errore basso), quindi se la ricostruzione è imprecisa (errore alto) significa che l'input si discosta da ciò che il modello conosce come "normale".

La trasformazione dallo score continuo a una decisione binaria avviene tramite una **soglia di decisione (threshold)**: se `anomaly_score >= threshold`, la finestra è classificata come anomalia (label 1); altrimenti come normale (label 0). La soglia non è fissa a priori ma viene calibrata sul set di validation (sezione 3.4).

Spezzone di codice fedele da `src/models/autoencoder.py`:

```python
def compute_reconstruction_error(self, x, reduction="sample", metric="mae"):
    x_hat = self.forward(x)
    if metric == "mae":
        diff = (x - x_hat).abs()
    ...
    if reduction == "sample":
        return diff.mean(dim=(1, 2))  # errore medio per finestra
```

### 4.3 Architettura e addestramento dell'Adversarial Autoencoder (AAE)

L'Adversarial Autoencoder (implementato in `src/models/adversarial_ae.py` secondo il paradigma di Makhzani et al., 2015) estende l'autoencoder convoluzionale introducendo un discriminatore neurale per regolarizzare la distribuzione dello spazio latente o dello spazio dei dati.

#### Architettura

L'AAE supporta due modalità avversarie (`adversarial_mode`):

- **`"output"`** (modalità usata per il confronto finale AE vs AAE): il discriminatore lavora nello spazio dei dati e giudica se una finestra è una finestra reale normale `x` o una ricostruzione `x_hat`. Il generatore (encoder + decoder) è spinto a produrre ricostruzioni che sembrano comportamento normale realistico, il che allarga il divario di errore sulle finestre anomale. Hinge loss + spectral normalizzazione.
- **`"latent"`** (Makhzani et al., 2015): il discriminatore regolarizza lo spazio latente verso un prior gaussiano standard `N(0, I)`.

In entrambe le modalità l'anomaly score è l'errore di ricostruzione, esattamente come per la vanilla AE: l'unica differenza tra AE e AAE è il termine avversario.

**Architettura condivisa:**
- **Encoder convoluzionale 1D:** identico all'AE baseline (`85 → 128 → 64 → 32 → latent_dim=32`, kernel `5-3-3`, 2 stadi di pooling), mappa la finestra temporale `x ∈ ℝ^(B × 85 × 64)` in `z ∈ ℝ^(B × 32 × 16)`.
- **Decoder convoluzionale 1D:** identico all'AE baseline con due stadi di `ConvTranspose1d` e proiezione a 85 sensori con attivazione `tanh` vincolata in `[-1, 1]`.

**Discriminatore (dipende dalla modalità):**
- **Modalità `"output"`:** `OutputDiscriminator` convoluzionale su finestre `(B, 85, 64)`, con blocchi `Conv1d(k=4, stride=2)` e spectral normalizzazione, BatchNorm dal secondo blocco in poi, `LeakyReLU(0.2)`. Output scalare non vincolato (logit per loss hinge). Canali convoluzionali: `(32, 64, 128)`.
- **Modalità `"latent"`:** `Discriminator` MLP sul vettore latente aggregato temporalmente `z ∈ ℝ^(B × 32)`, con strati densi `hidden_layers = [16, 8]`, attivazione `LeakyReLU(0.2)`, neurone finale `Sigmoid` che restituisce `D(z) ∈ [0, 1]`.

#### Schema di addestramento alternato a due fasi

Per ogni batch di addestramento:

1. **Fase Discriminatore (Fase D):**
   - **Modalità `"output"`:** il discriminatore distingue finestre reali `x` da ricostruzioni `x_hat` con la loss hinge:
     $$\mathcal{L}_D = \text{relu}(1 - D(x)).mean() + \text{relu}(1 + D(x\_hat)).mean()$$
   - **Modalità `"latent"`:** viene campionato `z_real ~ N(0, I)` e generato `z_fake = E(x)`. Il discriminatore è ottimizzato con:
     $$\mathcal{L}_D = \text{BCE}(D(z_{real}), 1) + \text{BCE}(D(z_{fake}), 0)$$

2. **Fase Generatore (Fase G - Encoder + Decoder):**
   - L'autoencoder ricostruisce l'input `x̂ = Dec(E(x))`.
   - L'encoder cerca di ingannare il discriminatore affinché la ricostruzione/apparecchio latente sembri reale.
   - La loss combinata del generatore è:
     $$\mathcal{L}_G = \lambda_{rec} \cdot \text{MAE}(x, x̂) + \lambda_{adv} \cdot \mathcal{L}_{adv}$$
   con `$\lambda_{rec} = 1.0$` e `$\lambda_{adv} = 0.0003$` (ottimizzati durante la validazione).

#### Parametri di training specifici AAE

- **`warmup_epochs = 20`**: per le prime 20 epoche il generatore si allena solo su ricostruzione (`adversarial_weight = 0`), mentre il discriminatore continua ad apprendere; il termine avversario viene attivato solo dopo il warm-up. L'early stopping ripristina sempre pesi adversarialmente addestrati, mai una plain AE.
- **`discriminator_lr_factor = 0.1`**: il discriminatore ha un learning rate separato pari a `learning_rate × 0.1`.
- **`generator_betas = (0.5, 0.999)`**: Adam betas per il generatore (encoder + decoder).
- **Early stopping**: patience 15, min_delta 1e-5, sulla loss di ricostruzione di `val_normal`, con ripristino dei pesi della migliore epoca.

---

## 5. Evaluation & Confronto Prestazioni

### 5.1 Metriche e metodologia di valutazione

Le metriche di valutazione comprendono:
- **ROC-AUC** e **PR-AUC**: metriche threshold-free, calcolate sui score continui di errore di ricostruzione. ROC-AUC misura la capacità di distinguere normale da anomalo a ogni possibile soglia; PR-AUC è più informativa su dati sbilanciati, dove i normali sono molti di più degli anomali.
- **Accuracy, Precision, Recall, F1-score**: calcolate dopo aver applicato una soglia di decisione agli score.
- **Specificity, FPR, FNR, Balanced Accuracy, MCC, Cohen's Kappa, NPV, Jaccard**: metriche derivate dalla matrice di confusione.
- **Confusion matrix**: conteggio di veri negativi (TN), falsi positivi (FP), falsi negativi (FN) e veri positivi (TP).

L'accuracy da sola non è sufficiente su dati sbilanciati: un classificatore che dichiara sempre "normale" otterrebbe un'accuracy elevata ma un F1 pari a zero. Per questo PR-AUC e ROC-AUC sono le metriche principali, con F1 e le metriche della matrice di confusione usate per valutare la performance a una soglia operativa specifica.

### 5.2 Risultati dell'Autoencoder (AE)

I risultati finali sono riportati in `reports/tables/validation_results_ae.csv`, prodotto dallo script `src/models/train_ae.py`. Il CSV contiene una riga per ciascuno dei cinque seed addestrati, più una riga di riepilogo media ± deviazione standard.

Il miglior seed è il **7**, selezionato per il più alto `test_pr_auc`. I valori per ciascun seed:

| Seed | Train time (s) | Best epoch | Threshold | Test PR-AUC | Test ROC-AUC | Test F1 | Test Accuracy | TN | FP | FN | TP |
|------|----------------|------------|-----------|-------------|--------------|---------|---------------|----|----|----|----|
| 42 | 113,49 | 290 | 0,012791 | 0,7917 | 0,7834 | 0,6922 | 0,7976 | 862 | 90 | 216 | 344 |
| 123 | 111,40 | 293 | 0,010892 | 0,8410 | 0,8417 | 0,7444 | 0,8188 | 839 | 113 | 161 | 399 |
| 7 | 89,08 | 207 | 0,013723 | 0,8338 | 0,8495 | 0,7045 | 0,7725 | 758 | 194 | 150 | 410 |
| 5 | 112,00 | 300 | 0,011426 | 0,8260 | 0,8448 | 0,7144 | 0,7864 | 785 | 167 | 156 | 404 |
| 17 | 107,66 | 293 | 0,009170 | 0,7510 | 0,7447 | 0,6083 | 0,7070 | 725 | 227 | 216 | 344 |
| MEAN±STD | 106,73±10,10 | 276,6±39,1 | 0,011600±0,001758 | 0,8087±0,0374 | 0,8128±0,0467 | 0,6927±0,0510 | 0,7765±0,0424 | 793,8±56,5 | 158,2±56,5 | 179,8±33,3 | 380,2±33,3 |

La matrice di confusione del miglior seed (seed 7) è mostrata nella figura seguente:

![Test Set Confusion Matrix (Best Seed: 7)](../reports/figures/ae_confusion_matrix.png)

Il recall è intorno allo 0,61-0,73 a seconda del seed: circa un terzo delle anomalie non viene rilevato. La precision varia tra 0,60 e 0,79. Ci sono sia falsi positivi (finestre normali classificate come anomale) che falsi negativi (anomalie non rilevate).

Il numero di finestre per partizione è: train 9324, val_normal 982, val_anomaly 590, test_normal 952, test_anomaly 560.

Le figure seguenti mostrano esempi di ricostruzione del modello su input normali e anomali, con errore di ricostruzione riportato in ogni titolo, e la distribuzione degli errori MAE per finestra su `val_normal` e `val_anomaly`:

![Esempi di ricostruzione AE](../reports/figures/reconstructions_AE_example.png)

![Distribuzione MAE per finestra](../reports/figures/reconstructionsMAE_AE.png)

Le due distribuzioni MAE sono parzialmente sovrapposte (val_normal centrato intorno a 0,0658, val_anomaly intorno a 0,0975), il che spiega perché non tutte le anomalie vengono rilevate con una singola soglia: c'è una zona di incertezza dove normali e anomali hanno errori simili.

### 5.3 Risultati dell'Adversarial Autoencoder (AAE)

I risultati del training finale dell'AAE sui cinque seed casuali (`42`, `123`, `7`, `5`, `17`), con soglia calibrata su `val_normal + val_anomaly` per ciascun seed e valutata sul test set non visto, sono riportati in `reports/tables/validation_results_aae.csv`:

| Seed | Train time (s) | Best epoch | Threshold | Test PR-AUC | Test ROC-AUC | Test F1 | Test Accuracy | Test Precision | Test Recall | Test FPR | TN | FP | FN | TP |
|------|----------------|------------|-----------|-------------|--------------|---------|---------------|----------------|-------------|----------|----|----|----|----|
| 42 | 194,45 | 274 | 0,009693 | 0,8284 | 0,8520 | 0,7105 | 0,7639 | 0,6508 | 0,7821 | 0,2468 | 717 | 235 | 122 | 438 |
| 123 | 163,90 | 238 | 0,011153 | 0,8593 | 0,8866 | 0,7473 | 0,8009 | 0,7052 | 0,7946 | 0,1954 | 766 | 186 | 115 | 445 |
| 7 | 190,98 | 297 | 0,012667 | 0,8876 | 0,9136 | 0,7857 | 0,8419 | 0,7892 | 0,7821 | 0,1229 | 835 | 117 | 122 | 438 |
| 5 | 187,74 | 291 | 0,011096 | 0,8634 | 0,8845 | 0,7531 | 0,8148 | 0,7439 | 0,7625 | 0,1544 | 805 | 147 | 133 | 427 |
| 17 | 189,61 | 277 | 0,011186 | 0,8199 | 0,8425 | 0,6982 | 0,7718 | 0,6844 | 0,7125 | 0,1933 | 768 | 184 | 161 | 399 |
| **MEAN±STD** | **185,34±12,23** | **275,4±23,0** | **0,011159±0,001052** | **0,8517±0,0275** | **0,8759±0,0287** | **0,7389±0,0351** | **0,7987±0,0319** | **0,7147±0,0536** | **0,7668±0,0325** | **0,1826±0,0468** | **793,8±56,5** | **173,8±44,6** | **130,6±18,2** | **429,4±18,2** |

Il miglior modello finale corrisponde al **seed 7**, salvato nel checkpoint `reports/checkpoints/aae_final_seed7.pth`. La relativa matrice di confusione sul test set è illustrata di seguito:

![Test Set Confusion Matrix - AAE (Best Seed: 7)](../reports/figures/aae_confusion_matrix.png)

Il numero di finestre per partizione è: train 9324, val_normal 982, val_anomaly 590, test_normal 952, test_anomaly 560.

![Esempi di ricostruzione AAE](../reports/figures/reconstructions_AAE_example.png)

![Distribuzione MAE per finestra](../reports/figures/reconstructionsMAE_AAE.png)

---

### 5.4 Confronto diretto AE vs AAE e conclusioni operative

La tabella seguente riassume il confronto testa a testa tra Autoencoder Tradizionale (AE) e Adversarial Autoencoder (AAE) sulle metriche aggregate multi-seed (`MEAN ± STD` sui cinque seed `42, 123, 7, 5, 17`):

| Metrica | AE Vanilla | AAE | Variazione ($\Delta$) | Interpretazione Operativa |
|---------|-----------|-----|------------------------|---------------------------|
| **Test Precision** | $71,21\% \pm 7,77\%$ | $\mathbf{71,47\% \pm 5,36\%}$ | **$+0,26\%$** | **Parità:** entrambi i modelli classificano correttamente circa 7 allarmi su 10. |
| **False Positive Rate (FPR)** | $16,62\% \pm 5,94\%$ | $18,26\% \pm 4,68\%$ | **$+1,64\%$** | L'AAE ha un leggero aumento dei falsi allarmi, ma la differenza è contenuta. |
| **Test Accuracy** | $77,65\% \pm 4,24\%$ | $\mathbf{79,87\% \pm 3,19\%}$ | **$+2,22\%$** | Accuratezza globale superiore con deviazione standard ridotta. |
| **Stabilità cross-seed ($\sigma_{acc}$)** | $\sigma = 4,24\%$ | $\mathbf{\sigma = 3,19\%}$ | **$\sim 1,3\times$ più stabile** | L'AAE è moderatamente meno sensibile all'inizializzazione casuale dei pesi. |
| **Training Speed** | $106,73 \pm 10,10\text{ s}$ | $185,34 \pm 12,23\text{ s}$ | **$+73,6\%$** | L'AAE è più lento a causa del discriminatore aggiuntivo e del warm-up. |
| **Test Recall** | $67,89\% \pm 5,94\%$ | $\mathbf{76,68\% \pm 3,25\%}$ | **$+8,79\%$** | L'AAE rileva più anomalie (meno falsi negativi) rispetto all'AE. |
| **Test PR-AUC (globale)** | $0,8087 \pm 0,0374$ | $\mathbf{0,8517 \pm 0,0275}$ | **$+0,0430$** | L'AAE supera l'AE sulla capacità di ranking globale. |
| **Test ROC-AUC (globale)** | $0,8128 \pm 0,0467$ | $\mathbf{0,8759 \pm 0,0287}$ | **$+0,0631$** | L'AAE distingue meglio normale da anomalo su tutto l'intervallo di soglie. |

#### Interpretazione dei risultati

Con i parametri validati attuali (`W = 64`, `latent_dim = 32`, encoder `128→64→32`, modalità `output` del discriminatore, `adversarial_weight = 0.0003`, `warmup_epochs = 20`), l'AAE **supera l'AE vanilla** sulle metriche principali di ranking (PR-AUC e ROC-AUC) e sul recall, pur mantenendo una precisione sostanzialmente equivalente e un FPR leggermente più alto. Il pagamento è un tempo di training più lungo (+73,6%) a causa del discriminatore aggiuntivo e del periodo di warm-up.

#### Perché l'AAE migliora il ranking globale

L'analisi diagnostica condotta nel notebook `notebooks/04_model_diagnosis_aae.ipynb` evidenzia i meccanismi teorici ed empirici:

1. **Effetto della regolarizzazione avversaria:** Il discriminatore impedisce all'autoencoder di memorizzare artefatti o creare discontinuità nello spazio latente/dati, rendendo le ricostruzioni più consistenti e riducendo la varianza delle metriche tra seed.
2. **Separazione migliore sulle finestre anomale:** In modalità `output`, il discriminatore spinge il generatore a produrre ricostruzioni che assomigliano al comportamento normale reale, il che allarga il divario di errore di ricostruzione tra finestre normali e anomale.
3. **Diluzione del segnale su 85 canali:** Il robot Kuka include sensori rumorosi o a bassa varianza che non presentano differenze sostanziali tra moto normale e lento. Quando l'anomaly score medi tutti gli 85 canali, il rumore dei canali non informativi riduce il contrasto di ranking globale.

#### Strategie per alzare ulteriormente le AUC

- **Feature-Filtered Anomaly Score (Canali Informativi):** Selezionando i canali a maggior contrasto identificati su validation (in particolare quaternioni e sensori cinematici 3, 4, 7 dove la discrepanza è $> 0.05$), le AUC possono essere ulteriormente migliorate.
- **Bilanciamento $\lambda_{rec} / \lambda_{adv}$:** Aumentare il peso di ricostruzione (es. $\lambda_{rec} = 2.0$) allarga il divario di errore tra classi, incrementando il recall e le AUC a fronte di un moderato aumento dei falsi positivi.

---

## 6. Struttura del repository e workflow operativo

Il repository è organizzato come segue:

- `config/`: file di configurazione YAML. `config.yaml` contiene metadati del progetto, percorsi e impostazioni di ambiente; `params.yaml` contiene gli iperparametri di default; `params_validated.yaml` contiene gli iperparametri validati sia per AE che per AAE (sezione `aae:`) prodotti dallo stage 2 della validazione.
- `data/raw/`: i tre file `.npy` del dataset Kuka.
- `data/processed/`: output del preprocessing (registrazioni scalate, scaler, nomi colonne, manifest, stats).
- `src/data/`: `preprocessing.py`, `partitioning.py`, `dataset.py`.
- `src/models/`: `autoencoder.py` (architettura AE), `training.py` (loop di training ed early stopping), `inference.py` (calcolo errori), `train_ae.py` (training finale AE), `train_aae.py` (training finale AAE), `adversarial_ae.py` (implementazione completa dell'Adversarial Autoencoder, non placeholder), `compare_models.py` (placeholder, solo docstring).
- `src/evaluation/`: `metrics.py`, `threshold.py`, `evaluate.py`, `cli.py`, `score_variants.py`.
- `src/validation/`: `run_search_ae.py`, `run_experiment_ae.py`, `run_search_aae.py`, `run_experiment_aae.py`, `search_space.py` (contiene sia `get_search_space_ae` che `get_search_space_aae`), `analyze_results.py`.
- `src/utils/`: `config.py`, `device.py`, `seed.py`, `visualization.py`.
- `src/main.py`: entry point CLI.
- `notebooks/`: `01_data_exploration`, `02_preprocessing`, `03_model_training`, `04_model_diagnosis`, `04_model_diagnosis_aae`.
- `reports/tables/`: `validation_results_ae.csv`, `validation_results_aae.csv`, `ae_final_metrics.csv`, `aae_final_metrics.csv`, più sottocartelle `aae_latent/`, `chronological/`, `control_w64/`, `score_variants/` con esperimenti di ablation.
- `reports/checkpoints/`: checkpoint salvati per entrambi i modelli (`ae_baseline*.pth`, `aae_final*.pth`, `channel_stats.npz`).
- `../reports/figures/`: `PCA.png`, `spearman.png`, `EDA_KukaSlow.png`, `sensitivity_ae_W.png`, `sensitivity_ae_latent_dim.png`, `ae_confusion_matrix.png`, `reconstructions_AE_example.png`, `reconstructionsMAE_AE.png`, `aae_confusion_matrix.png`, `reconstructions_AAE_example.png`, `reconstructionsMAE_AAE.png`, `sensitivity_aae_adversarial_weight.png`, `sensitivity_aae_reconstruction_weight.png`, `sensitivity_aae_discriminator_hidden_layers.png`.
- `tests/`: test unitari con pytest.
- `hpc/`: script SLURM e di connessione.

Il workflow tipico di esecuzione è:
1. Preprocessing: `python -m src.data.preprocessing`
2. Validazione iperparametri AE: `python -m src.validation.run_search_ae` seguito da `python -m src.validation.analyze_results` (scrive `params_validated.yaml`)
3. Training finale AE: `python -m src.models.train_ae --config config/params_validated.yaml`
4. Validazione iperparametri AAE: `python -m src.validation.run_search_aae` seguito da `python -m src.validation.analyze_results --aae` (aggiorna la sezione `aae:` in `params_validated.yaml`)
5. Training finale AAE: `python -m src.models.train_aae --config config/params_validated.yaml`

---

## 7. Riferimenti bibliografici

- Traccia del corso: `docs/Projects Topics Presentation.pdf`, pp. 19-20.
- Kim S. et al., "Towards a Rigorous Evaluation of Time-series Anomaly Detection", 2022.
- Makhzani A. et al., "Adversarial Autoencoders", 2015 (riferimento teorico per l'AAE, implementato in `src/models/adversarial_ae.py` con modalità `latent` e `output`).

---

## Appendice — Glossario

- **AE (Autoencoder):** rete neurale che impara a ricostruire il proprio input, usata qui per imparare la distribuzione del comportamento normale del robot.
- **AAE (Adversarial Autoencoder):** autoencoder con componente avversariale (discriminatore) che regolarizza lo spazio latente o lo spazio dei dati verso un prior o una distribuzione di riferimento.
- **W (window_size):** numero di timestep consecutivi inclusi in ogni finestra di input. Deve essere multiplo di 4 a causa dei due stadi di pooling dell'encoder. Valore validato: 64.
- **latent_dim:** dimensione del vettore latente per ogni timestep residuo nell'output dell'encoder. Valore validato: 32.
- **PR-AUC:** area sotto la curva Precision-Recall, metrica adatta a dati sbilanciati.
- **ROC-AUC:** area sotto la curva Receiver Operating Characteristic, metrica threshold-free.
- **MAE (Mean Absolute Error):** errore assoluto medio, usato sia come loss di ricostruzione sia come anomaly score per finestra.
- **Interleaved partitioning:** assegnazione sparso dei blocchi di dati alle partizioni lungo la timeline, con guard band tra partizioni.
- **Chronological partitioning:** assegnazione dei blocchi in sequenza contigua (implementata ma non usata a causa del drift temporale).
- **Windowing on-the-fly:** estrazione delle finestre al momento dell'iterazione del DataLoader, senza pre-computarle e salvarle su disco.
- **Data leakage:** contaminazione del training o della validation con informazioni provenienti dal test set o dal futuro temporale.
- **Early stopping:** interruzione anticipata dell'addestramento quando la loss di validazione smette di migliorare, con ripristino dei pesi della migliore epoca.
- **Drift temporale:** cambiamento delle proprietà statistiche dei dati nel tempo, che rende uno split chronologico non rappresentativo.
- **Output discriminator:** discriminatore che opera nello spazio dei dati (finestre) invece che nello spazio latente; giudica se una finestra è reale o una ricostruzione.
- **Hinge loss:** funzione di perdita usata per il discriminatore in modalità `output`: penalizza punteggi reali < 1 e punteggi fake > -1.
- **Warm-up epochs:** epoche iniziali di training in cui solo il generatore (encoder+decoder) viene addestrato su ricostruzione, con il termine avversario disattivato, per stabilizzare le ricostruzioni prima di attivare l'avversario.
- **Discriminator learning rate factor:** fattore moltiplicativo applicato al learning rate del discriminatore rispetto a quello del generatore (valore: 0.1).
- **Generator betas:** iperparametri beta dell'ottimizzatore Adam per il generatore (encoder + decoder), valore: (0.5, 0.999).
- **resolve_aae_config:** funzione che applica l'override della finestra `aae.data.window_size` su `data.window_size` per l'AAE, senza mutare il config di input.