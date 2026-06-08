# CompGen

**Matteo Rizzi — Matematica, Università degli Studi di Trieste**

Progetto d'esame. Implementazione di un framework di inferenza basato su **synthetic likelihood gaussiana** e **Fisher Information Matrix** per stimare i tassi di switching fenotipico $\theta = (p_{AB}, p_{BA})$ in un modello agent-based di crescita tumorale spaziale.

---

## Obiettivo

Valutare quantitativamente quanta informazione sui tassi di switching fenotipico è contenuta negli snapshot spaziali di tessuto tumorale, tramite:

- costruzione della synthetic likelihood gaussiana su statistiche spaziali riassuntive
- stima dei parametri via MLE su griglia
- calcolo della Fisher Information Matrix (FIM) per l'analisi di identificabilità locale
- confronto con le stime ABC della tesi di riferimento (Ruoppolo)

---

## Struttura della repository

```
CompGen/
│
├── data/                        # Dataset reali (10x Genomics Visium)
│   ├── HCC3.csv                 # Epatocarcinoma — campione ad alta plasticità
│   └── ICC.csv                  # Colangiocarcinoma — campione a plasticità moderata
│
├── Simulated_analysis.ipynb     # Validazione su dati sintetici (ground truth noto)
├── real_data_analysis_ICC.ipynb # Analisi su dati reali — ICC-1
├── real_data_analysis_HCC.ipynb # Analisi su dati reali — HCC-3
│
├── models.py                    # Modello agent-based (da Ruoppolo)
├── tumor_simulation.py          # Simulatore del modello (da Ruoppolo)
├── utils.py                     # Statistiche spaziali: Moran's I, cladi (da Ruoppolo)
│
└── Project_Proposal.pdf         # Proposta iniziale del progetto. Il proposal ha subito delle variazioni specificate all'interno del notebook sui dati simulati
```

---

## Metodo

Il modello di riferimento è lo *Switching Growth Model* di Ruoppolo: cellule di fenotipo epiteliale ($A$) e mesenchimale ($B$) crescono su una griglia esagonale con probabilità di transizione $p_{AB}$ e $p_{BA}$ per divisione.

Il vettore di statistiche riassuntive è:

$$S = \bigl(\text{Fraction}_A,\ \text{Moran}^{(1)}_{AA},\ \text{Moran}^{(2)}_{AA},\ \sqrt{N_{\text{cladi}}^A},\ \sqrt{N_{\text{cladi}}^B}\bigr)$$

La synthetic likelihood gaussiana è costruita stimando $\hat{\mu}(\theta)$ e $\hat{\Sigma}(\theta)$ tramite simulazioni Monte Carlo, con standardizzazione fissa in un punto di riferimento $\theta_{\text{ref}}$ per garantire comparabilità della superficie su tutta la griglia.

La FIM è calcolata nella forma completa (termine $\nabla_\theta \mu$ e termine $\nabla_\theta \Sigma$) tramite differenze finite centrali, e analizzata tramite autovalori, numero di condizionamento e bound di Cramér-Rao.

---

## Risultati principali

| Regime | Caso | Condizionamento FIM | Concordanza ABC |
|---|---|---|---|
| Sintetico (ground truth noto) | griglia $[0.05, 0.5]^2$ | $\leq 2$ | Ottima |
| Plasticità moderata | ICC-1 | $1.75$ | Buona |
| Alta plasticità | HCC-3 | $4.19$ | Parziale ($p_{BA}$: $1.8\sigma$) |

In regime di alta plasticità (Moran $\approx 0.025$) la synthetic likelihood gaussiana raggiunge un limite strutturale: qualunque combinazione di statistiche scalari gaussiane produce o una covarianza degenere o una gaussianità multivariata inaffidabile. Questo spiega perché ABC ricorre al test KS sulla distribuzione completa dei cladi invece di un riassunto scalare.

---

## Codice di terze parti

`models.py`, `tumor_simulation.py` e `utils.py` sono presi dal codice della tesi di:

> Ruoppolo, E. — *Switching Growth Model*, Università degli Studi di Trieste.

I tre notebook e l'analisi statistica sono originali.


