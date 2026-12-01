# Piano: GUI PySide6 per MGCS_pytools

Stato: **bozza condivisa** — da rivedere insieme prima di iniziare l'implementazione.

## 1. Decisioni prese

| Tema | Decisione |
|---|---|
| Framework | PySide6 (Qt 6) con matplotlib integrato (`FigureCanvasQTAgg`) |
| Primo workflow | Membership fotometrica + reddening differenziale (MCMC in una fase successiva) |
| Formati catalogo | CSV, TSV, FITS, HDF5 (lettura e scrittura) |
| Utenti | Chiunque: GUI guidata, tooltip su ogni parametro, help contestuale, docs HTML offline richiamabili dalla GUI |
| Core | Si può adattare e ottimizzare, **a patto che i risultati non peggiorino** (garantito da test di regressione) |
| Plotting | Da riformulare |
| Distribuzione | GUI come extra opzionale: `pip install "mgcs-pytools[gui]"`, comando `mgcs-gui`. La libreria resta usabile senza Qt |
| Lingua | GUI e documentazione in **inglese (US)** |
| Coordinate | Tre sistemi supportati: sky RA/DEC (gradi), piano tangente (unità scelta dall'utente), coordinate detector (pixel + scala arcsec/pix) |
| Stile/UX | Funzionalità prima; hardening di stile e UX in una fase dedicata a GUI funzionante |
| Branch | `feat/gui` (da `modernize-mgcs-pytools`), una PR per fase |
| Validazione | Caso reale NGC 6749 (cataloghi in `test_catalogs/`, non versionati) confrontato con i risultati del paper 2026A&A...707A.258R |
| Fonte di verità | **La repo attuale**. Il notebook `decontamination_final.ipynb` usa una versione primordiale del codice ed è solo un riferimento storico |
| Area per il riscalamento | Le stelle di campo si riscalano con l'area del **campo parallelo** (`n_sub = n_field · A_subfov / A_parallel`), come fa già la libreria |
| Default di membership | 3 stelle mediane per cella, **100** realizzazioni Monte Carlo, soglia **0.6** per le stelle di riferimento del reddening. Sono i valori del run del paper (il testo del paper riporta 10 / 1000 / 0.9 per errore). Tutti modificabili dalla GUI |

## 2. Principi

1. **Rete di sicurezza prima di tutto**: nessun refactor del core prima di avere test "golden" che congelano i risultati attuali.
2. **Un'unica fonte di verità per i parametri**: una dataclass con metadati (etichetta, unità, range, default, testo di aiuto, ancora della documentazione) genera form, tooltip, validazione *e* la pagina di riferimento della documentazione.
3. **La GUI non contiene logica scientifica**: chiama solo funzioni pubbliche della libreria. Tutto ciò che fa la GUI deve essere riproducibile da script.
4. **Niente pyplot nella libreria**: le figure si creano con `matplotlib.figure.Figure`, così funzionano identiche in Qt, Jupyter e in modalità headless, senza stato globale.
5. **Riproducibilità**: seed esplicito, sessione salvabile (file `.mgcs.json`), pulsante "esporta script Python equivalente".

## 3. Architettura proposta

```
src/mgcs_pytools/
├── io.py                          # NUOVO: read_catalog / write_catalog / inspect_catalog
├── statistical_membership/
│   ├── config.py                  # NUOVO: PhotometricConfig, DRParams (+ metadati e validazione)
│   ├── membership.py              # + callback di avanzamento, cancellazione, rng
│   ├── dr_correction.py           # + rotate_cmd / unrotate_cmd pubbliche, niente pyplot
│   └── ...
├── plotting/                      # RIFORMULATO (utils.plotting resta come alias compatibile)
│   ├── cmd.py  membership.py  reddening.py  voronoi.py  mcmc.py
│   └── _style.py
└── gui/                           # NUOVO, richiede l'extra [gui]
    ├── __init__.py                # import pigro di PySide6, errore chiaro se manca
    ├── app.py                     # main() -> entry point `mgcs-gui`
    ├── main_window.py             # menu, barra di stato, stepper laterale
    ├── session.py                 # salvataggio/caricamento sessione .mgcs.json
    ├── workers.py                 # QThread worker: progress, log, risultati intermedi, cancel
    ├── help.py                    # apertura docs offline alla pagina/ancora giusta
    ├── widgets/
    │   ├── mpl_canvas.py          # canvas + toolbar di navigazione matplotlib
    │   ├── param_form.py          # form generato dai metadati della dataclass
    │   ├── catalog_panel.py       # scelta file, HDU/chiave, anteprima, mappatura colonne
    │   ├── roi_editor.py          # PolygonSelector sul CMD ruotato
    │   └── log_panel.py           # logging.Handler -> segnale Qt
    └── panels/
        └── photometry.py          # workflow guidato a step
```

### Flusso utente (pannello fotometrico)

Uno **stepper** laterale; ogni step si abilita quando il precedente è valido.

1. **Dati** — carica catalogo cluster e campo parallelo; scelta HDU (FITS) o chiave/dataset (HDF5); anteprima tabellare; mappatura colonne (RA, DEC, mag1, mag2, err1, err2) con riconoscimento automatico dei nomi comuni (`RA`, `RAJ2000`, `ALPHA_J2000`, …); report di righe con NaN.
2. **Parametri** — form con tooltip, pulsante "?" che apre la sezione della documentazione, validazione in tempo reale, "ripristina default".
3. **ROI** — CMD ruotato (abscissa/ordinate) con `PolygonSelector`: vertici trascinabili, tabella vertici modificabile, conteggio stelle di riferimento nel poligono, import/export ROI in JSON.
4. **Esecuzione** — avanzamento (iterazione / gruppo spaziale), log in diretta, grafici intermedi (mappa ΔE(B−V), CMD corretto), pulsante **Interrompi**.
5. **Risultati** — schede: overview, snapshot di decontaminazione, mappa spaziale, mappa di reddening, griglia Voronoi per gruppo; slider della soglia di membership che aggiorna i grafici; esportazione catalogo (CSV/TSV/FITS/HDF5), figure (PNG/PDF/SVG), sessione e script Python equivalente.

### Concorrenza

Calcolo in un `QThread` con un worker `QObject`. Il core riceve due callable opzionali:
`progress_callback(report: IterationReport)` e `should_stop() -> bool`
(se `True`, il core solleva `PipelineCancelled` in un punto sicuro). Nessun `multiprocessing` nella v1.

## 4. Fasi

Ogni fase = uno o più commit atomici (Conventional Commits) e una PR, con i quattro controlli di AGENTS.md verdi.

### Fase 1 — Rete di sicurezza (test di regressione) ✅
- Script `tests/data/make_golden.py` che esegue l'attuale `compute_statistical_membership` su 3 dataset sintetici con seed fisso (metodo `analytical`, `montecarlo`, griglia `wkmeans`) e salva `membership`, `delta_ebv`, magnitudini corrette.
- `tests/test_golden_membership.py`: confronto **esatto** (`allclose`, tolleranza numerica) per i casi deterministici; confronto **statistico** per `montecarlo` (il flusso casuale cambierà quando si introduce `rng`).
- Script di benchmark (`benchmarks/bench_membership.py`) per misurare le ottimizzazioni.
- **Validazione su dati reali (NGC 6749)**: script `validation/ngc6749.py` che esegue la pipeline sui cataloghi di `test_catalogs/` con i parametri del paper e confronta i numeri chiave (membri, distribuzione di membership, ΔE(B−V)) con quelli pubblicati, più il confronto con i membri da moti propri Gaia+HST. Non gira in CI (cataloghi non versionati): test marcato `validation`, eseguito localmente prima di ogni PR che tocca il core.

### Fase 2 — Adattamento del core ✅ (2a–2f)
Stato: completata su `feat/gui`, un commit per punto, tutti i controlli verdi.
- 2c `rotate_cmd` / `unrotate_cmd` / `fit_fiducial_line`: risultati identici.
- 2a + 2e: `rng` esplicito, Monte Carlo vettoriale, filtro Voronoi vettoriale. NGC 6749 passa da 40 s a 12 s.
- 2b: `progress_callback` / `should_stop` / `PipelineCancelled`.
- 2d: `PhotometricConfig`; nuovi default 0.6 / Monte Carlo / 100; `dr_params` non più modificato.
- 2f: frame `sky` / `tangent` / `detector` con aree vere in arcsec².
- **Osservazione emersa nella 2f**: un solo spostamento di stella tra anelli (1 su 2700) cambia la classificazione del 3 % delle stelle, mentre le statistiche globali restano invariate. La griglia di Voronoi + dilatazione è molto sensibile alle piccole perturbazioni. Possibile miglioramento futuro: mediare la membership su più realizzazioni della griglia, ad esempio con un piccolo jitter dei punti.

- **2a. Riproducibilità**: parametro `rng: np.random.Generator | int | None` propagato a `get_membership` (montecarlo).
- **2b. Avanzamento e cancellazione**: `progress_callback`, `should_stop`, dataclass `IterationReport` (iterazione, gruppo, statistiche E(B−V) e membership, array intermedi). `plot_dred` / `plot_voronoi` diventano deprecati (warning) e reimplementati via callback.
- **2c. Rotazione CMD**: estrarre `rotate_cmd` / `unrotate_cmd` da `compute_differential_reddening` come funzioni pure e testate; il fit della linea fiduciale esposto separatamente per i grafici.
- **2d. Configurazione**: `PhotometricConfig` + `DRParams` con metadati, `validate()` (errori per campo), `to_dict` / `from_dict` / JSON. `dr_params` non viene più modificato in-place.
  - Validazioni "scientifiche" oltre a quelle di tipo e range. Esempio emerso dai test sintetici: con `ord_step` troppo grande rispetto all'estensione in ordinata della ROI la linea fiduciale ha solo 2 bin, diventa una retta, e il recupero del reddening crolla (correlazione con il valore iniettato 0.16 invece di 0.89). La GUI deve avvisare quando i bin sono meno di 3 (implementato in `PhotometricConfig.validate`).
- **2e. Ottimizzazioni** (ognuna con benchmark + test golden): vettorizzazione del metodo montecarlo (doppio ciclo Python `iter × celle`), profilazione di `_dilate_grid` e del Lloyd CVT, riuso degli `STRtree`.
- **2f. Sistemi di coordinate**: nuovo `CoordinateFrame` in config (`sky` in gradi, `tangent` con unità, `detector` con scala in arcsec/pix). Tutte le aree (sotto-FoV, FoV del campo parallelo, densità) vengono calcolate in **arcsec² veri** su un piano tangente comune: per `sky` proiezione gnomonica attorno al centro (risolve il fattore cos(δ) mancante), per `detector` moltiplicazione per la scala al quadrato. `parallel_fov` accetta un'unità esplicita.
  - Oggi la densità del campo usa un cerchio di raggio pari alla separazione massima dal centro: per un campo quadrato (ACS/WFC) l'area è sovrastimata di ~π/2. Proposta: densità = N_campo / area_campo_parallelo (o area dell'inviluppo convesso).
  - Per NGC 6749 (δ ≈ +1.9°) cos(δ) ≈ 0.9995: la correzione non cambia i risultati del paper, quindi è verificabile con i test golden.
- **2g. Punti da verificare scientificamente** — *non si modificano senza conferma*:
  - `compute_differential_reddening`: `indices[:, 1:]` scarta sempre il primo vicino, corretto per le stelle di riferimento (sono il vicino di se stesse) ma per le altre scarta il vicino più vicino reale.
  - `get_pts_in_regions` usa il predicato `intersects`: una stella esattamente sul bordo tra due celle viene contata due volte.

### Fase 3 — Riformulazione del plotting ✅
Stato: completata sul branch `feat/plotting` (parte da `feat/gui`).
- **Scelta di design:** pyplot si usa solo per creare una figura nuova quando non ne viene passata una, così `plt.show()` e i notebook continuano a funzionare. La GUI passa sempre la propria `Figure`, e un test verifica che in quel caso nessuna figura pyplot venga creata.
- Funzioni nuove per la GUI: `plot_rotated_cmd` (ROI + fiducial) e `plot_voronoi_grid` (PolyCollection, veloce).
- Correzioni: mappe in arcsec con l'Est a sinistra, scala colori simmetrica, `traceplots` con un solo pannello, pesi del modello nel VPD letti dalla catena.

- Nuovo package `mgcs_pytools.plotting` diviso per tema; `mgcs_pytools.utils.plotting` resta come re-export compatibile (con DeprecationWarning).
- Ogni funzione: firma tipizzata, parametri opzionali `fig`/`ax`, restituisce `Figure`, nessuna chiamata a `plt.*`, etichette derivate dai nomi delle bande.
- Correzioni note: in `plot_reddening_map` i `MultipleLocator(0.005/0.01°)` fissi (troppi tick o errore su campi ampi), `plt.ticklabel_format` che agisce sugli assi "correnti", scala colori simmetrica errata se ΔE(B−V) max < 0; mappe spaziali senza RA invertita né aspetto corretto per cos(δ).
- Correggere README/`boilerplate.py`, che citano `plot_differential_reddening_map` (inesistente).
- Test smoke su backend Agg (numero di assi, etichette, numero di punti disegnati).

### Fase 4 — I/O cataloghi (`mgcs_pytools.io`) ✅
Stato: completata sul branch `feat/io` (da `feat/gui`). Verificata sui tre cataloghi reali di NGC 6749; lo script di validazione ora la usa e dà risultati identici.

- `inspect_catalog(path)` → HDU/dataset disponibili, colonne, numero righe (per il selettore GUI).
- `read_catalog(path, format=None, hdu=None, key=None)` → `DataFrame`; riconoscimento da estensione: `.csv`, `.tsv`/`.tab`, `.fits`/`.fit`/`.fts` (anche `.gz`), `.h5`/`.hdf5`, più **ASCII separato da spazi/tab** (formato di output delle pipeline di riduzione HST, es. `NGC6749.CAT.v1`): intestazione su una riga con nomi del tipo `ra(1) dec(2) m6061c(6)` → suffisso `(N)` rimosso; per estensioni sconosciute si tenta lo sniffing del separatore.
  - Nomi di colonna duplicati (es. `SOURCE_ID` due volte nel CSV Gaia) resi univoci con avviso.
- **Selezione righe**: un catalogo può contenere sia il campo del cluster sia il campo parallelo (in `NGC6749.CAT.v1` le stelle del cluster hanno `m6061c > 0`, quelle del parallelo `m6062c > 0`, con colonne di magnitudine diverse). La GUI permette di usare **lo stesso file** per entrambi con due espressioni di filtro (`DataFrame.query`, es. `m6061c > 0 and oktot == 1`), più tagli di qualità e un valore "sentinella" di dato mancante (es. errore = 10, magnitudine = 0) convertito in NaN.
  - FITS tramite `astropy.table.Table`: conversione big-endian → nativo, colonne mascherate → NaN, colonne multidimensionali saltate con avviso.
  - HDF5: tabelle in formato astropy (via `h5py`, già dipendenza); `HDFStore` di pandas solo se è installato `tables` (non lo è oggi → extra opzionale).
- `write_catalog(df, path, format=None)` per gli stessi formati.
- Test con file temporanei per ogni formato.

### Fase 5 — Scheletro GUI ✅
Stato: completata sul branch `feat/gui-skeleton`. Dipendenza: `PySide6-Essentials`, senza i moduli aggiuntivi pesanti come WebEngine. Pagina "Data" funzionante su NGC 6749; gli step 2–5 sono segnaposto.

- Extra `[gui] = ["PySide6>=6.6"]`, script `mgcs-gui = "mgcs_pytools.gui.app:main"`; `pytest-qt` e PySide6 nel gruppo dev.
- Finestra principale, stepper, pannello cataloghi, pannello log, canvas matplotlib, menu Aiuto (documentazione offline, citazione, informazioni), salvataggio/caricamento sessione, file recenti.

### Fase 6 — Pannello membership fotometrica ✅
Stato: completata sul branch `feat/gui-photometry`. Verificata su NGC 6749 dall'inizio alla fine (dati → parametri → ROI → esecuzione → risultati ed esportazioni).
- Parametri: form generato dai metadati (`widgets/config_form.py`), preset dei filtri, stima dell'area del parallelo dall'inviluppo convesso delle stelle (`coordinates.footprint_area`), centro opzionale, validazione dal vivo.
- ROI: turn-off scelto con un clic sul CMD o a mano, poligono disegnato sul CMD ruotato (`PolygonSelector`), tabella dei vertici modificabile, stelle nella regione e linea fiduciale in tempo reale, import/export JSON.
- Esecuzione: worker nel thread pool con `progress_callback`/`should_stop`, barra per regione, mappa di ΔE(B−V) e CMD con membership aggiornati a ogni iterazione, pulsante Stop.
- Risultati: soglia regolabile (slider), schede overview / decontaminazione / distribuzione spaziale / mappa di reddening, esportazione catalogo (anche solo membri), figure (PNG/PDF/SVG) e script Python equivalente (`gui/script.py`).
- Pagina Dati: errore se target e parallelo usano lo stesso file con la stessa selezione; avviso per magnitudini 0 o ≥ 90 (codici di dato mancante). Corretto un bug per cui riaprendo una sessione si perdeva la mappatura delle colonne se il parallelo veniva caricato prima del target.

- Step 2–5 del flusso utente sopra, worker in `QThread`, esportazioni, generazione dello script Python equivalente.
- **Preset dei filtri** (modulo `statistical_membership/extinction.py`, dati + fonte per ogni valore): due menu a tendina (strumento/filtro per banda 1 e 2) che compilano `rband1`/`rband2`; i valori restano modificabili a mano. Vedi la tabella in sezione 5bis.

### Fase 7 — Documentazione e test GUI ✅
Stato: completata sul branch `feat/gui-docs`.
- Guida utente Sphinx in `docs/source/gui/`: una pagina per step con screenshot su NGC 6749 (tema chiaro, più uno scuro), sessioni, temi, aspect, aiuto.
- Riferimento dei parametri generato da `parameter_reference_rst()` (stessi testi dei tooltip) tramite la direttiva `.. mgcs-parameter-reference::` (`docs/source/_ext/mgcs_params.py`); sezioni e ancore in `PARAMETER_SECTIONS`.
- I pulsanti "?" aprono la pagina giusta (`gui/parameter_reference.html#param-...`); nuovo menu Help → "GUI user guide" e "Help on this step" (F1).
- Test di coerenza (`tests/test_doc_consistency.py`): ogni ancora ha una sezione, l'RST generato è valido, le ancore della GUI esistono nella guida, le immagini esistono.

- Sphinx: nuova sezione **"GUI user guide"** (installazione, una pagina per step con screenshot, ancore stabili usate dai pulsanti "?").
- Pagina **"Parameter reference"** generata automaticamente dai metadati di `PhotometricConfig` (stessi testi dei tooltip).
- Apertura della documentazione dalla GUI con `QDesktopServices.openUrl` sul file locale + ancora (niente QtWebEngine: troppo pesante).
- Test `pytest-qt` in modalità offscreen (`QT_QPA_PLATFORM=offscreen`): avvio finestra, caricamento catalogo, validazione form, esecuzione end-to-end su dataset piccolo.
- README aggiornato.

### Fase 8 — Pannello MCMC ✅
Stato: completata sul branch `feat/gui-mcmc`. Seconda scheda della finestra principale ("Proper-motion membership") con quattro step: dati, modello (componenti con prior, suggerimento dai dati, ρ = 0, isotropia), esecuzione (avanzamento, stop che conserva i passi, caricamento di una catena), risultati (burn-in e thinning, tabella dei parametri, trace, corner, VPD, membership per ogni componente, esportazioni). Core: `MixtureConfig`/`ComponentPrior` con K componenti, `MCMCEnsembleSampler.run()` con progress/stop e seed, `save_chain`/`load_chain`. Verificata su NGC 6749: stessi risultati del tutorial (1 438 membri, moto medio (−2.817, −5.991) mas/yr).
- Dopo la prova sul desktop: scelta delle mosse di emcee (`moves`), tempo di autocorrelazione come controllo di convergenza, esportazione della tabella dei parametri (CSV, TSV, LaTeX), colormap della membership, scheda rinominata "Proper motions", VPD con istogrammi bloccati agli assi e colorbar interna, trace plot leggibili nel tema scuro, warning nel pannello Log invece che nel terminale.
- **Da fare in una PR dedicata all'efficienza**: il campionamento usa un solo core (likelihood numpy); il notebook del paper usava un `multiprocessing.Pool`. L'opzione `parallel` della libreria esiste ma è segnata come più lenta: da profilare insieme al resto del tool.

Mixture con un numero arbitrario di componenti (il core lo supporta già: likelihood, prior e membership per componente); la GUI deve permettere di aggiungere e togliere componenti e mostrare la probabilità di ogni stella per ciascuna. Tabella dei prior per componente (μ₁, μ₂, σ₁, σ₂, ρ, pesi) → `qmin`/`qmax`, esecuzione passo-passo con stop, caricamento da HDF5, slider di burn-in, trace/corner/VPD, membership per componente.

## 5. Caso di validazione: NGC 6749 (paper II, A&A 707, A258, 2026)

### Dati
- `NGC6749.CAT.v1`: ACS/WFC F606W/F814W sul target (`m6061c`, `m8141c`, errori `sm6061`, `sm8141`) e WFC3/UVIS sul parallelo, ~7′ dal centro (`m6062c`, `m8142c`).
- La selezione **`m6061c > 0 and oktot == 1` dà esattamente 50 097 stelle**, lo stesso numero del paper. Il parallelo con `oktot == 1` ha 6090 stelle.
- `NGC6749_GAIAHUB_REWIND_CORR.csv`: 2789 stelle GaiaHub con PM corretti per i sistematici (`hst_gaia_pm{ra,dec}_wmean_corr[_error]`).

- **Catalogo di riferimento dei risultati**: `test_catalogs/NGC6749_cat_v1_membership_paper.csv`, copiato da `~/work/NGC6749/catalogs/NGC6749_cat_v1_membership.csv` in WSL. Contiene `membership_phot`, `membership_kin` e `delta_ebv` per le 50 097 stelle.
- Notebook che ha generato il risultato: `~/work/NGC6749/script_and_notebooks/decontamination_final.ipynb` (in WSL).

### Numeri da riprodurre
| Grandezza | Paper | Catalogo di riferimento | Rerun del notebook (`..._statmembership.csv`) |
|---|---|---|---|
| Stelle con membership fotometrica | 50 097 | 50 097 ✓ | 50 097 |
| Stelle con p_phot > 0.8 | 41 838 | **41 838 ✓** | 41 806 (rumore Monte Carlo) |
| Percentili 16/50/84 di p_phot | 0.69 / 0.94 / 1.00 | 0.80 / 0.97 / 0.99 ✗ | 0.79 / 0.97 / 1.00 |
| Stelle con p_kin / con p_kin > 0.8 | 2184 / 1416 | 2185 / **1416 ✓** | — |
| Membri cinematici (p > 0.8) con p_phot > 0.8 | 75 % | **61 %** (867/1416) ✗ | — |
| Iterazioni reddening+decontaminazione | 3 | — | 3 (numero fisso nel notebook) |
| PM medio (μα*, μδ) | (−2.82, −5.99) ± 0.008 mas/yr | — | — |

I conteggi p > 0.8 coincidono con il paper. I percentili e il 75 % no: probabilmente vengono da un altro run o da un'altra definizione. **Da chiarire.**

### Parametri: testo del paper, notebook e default della libreria
| Parametro | Paper (testo) | Notebook `decontamination_final` | Default libreria |
|---|---|---|---|
| Selezione | — | `oktot == 1`; cluster `m6061c != 0` (50 097), campo `m6062c != 0` (6090) | — |
| `rband1` / `rband2` (A/A_V) | — | **0.903 / 0.597** (F606W / F814W) | obbligatori |
| Turn-off (mag, colore) | — | **22.0 / 1.75** | obbligatori |
| ROI (piano ruotato) | — | `[[1.0, 0.40], [2.1, 0.40], [0.3, −0.05], [−0.2, −0.05]]` | interattiva se `None` |
| `nref` | (Milone+12: 30–100) | **20** | 50 |
| `ord_step` | (Milone+12: 0.4) | **0.2**, bin tra i limiti in ordinata della ROI | 0.1, bin tra min e max delle stelle di riferimento |
| Vicini per il reddening | — | coordinate detector `x`, `y` (pixel) | `racol` / `deccol` |
| Soglia membership delle stelle di riferimento | **0.9** | **0.6** | 0.8 |
| Contaminanti per anello (`minstars`) | "stesso numero" | **1000**, anelli costruiti con passo di 1″ → 5 gruppi | 200, bordi esatti con root-finding |
| Area del campo per `fov_ratio` | fov_field | **202² arcsec² (FoV di ACS)** | `parallel_fov` (deg²) |
| Griglia | Voronoi + merge | Voronoi semplice (iter=1, quindi nessun Lloyd) + dilatazione | stessa cosa (iter=1) |
| Stelle mediane per cella | **10** | **3** | 3 |
| Membership | Monte Carlo, **1000** realizzazioni | Monte Carlo, **100** realizzazioni | `analytical` |
| Stelle mai estratte | — | mantengono il valore dell'iterazione precedente | prendono p = 1 − n_sub/n (valore aggiornato) |
| Iterazioni | 3 (convergenza) | **3 fisse** | criterio di convergenza + `max_iter=20` |
| Maschera "correction threshold" | — | usa il ΔE(B−V) dell'ultima iterazione | usa il ΔE(B−V) cumulativo |

**Eq. 13**: nel notebook il denominatore è il numero di realizzazioni, p = 1 − (estrazioni della stella)/100. Ambiguità risolta.

### Possibili errori nel run di riferimento
1. **Area del campo parallelo**: il notebook divide per l'area di ACS (202² arcsec²), ma il campo parallelo è WFC3/UVIS. Il suo inviluppo convesso misurato è **164.5² arcsec²** (163² nominali); entrambi i campi hanno scala 0.040″/pix nel catalogo. Le stelle di campo verrebbero quindi riscalate di un fattore ~0.65 in meno: meno sottrazioni, membership più alte.
2. **Membership "stantie"**: una stella di una cella con stelle di campo che non viene mai estratta mantiene il valore dell'iterazione precedente invece di essere aggiornata.
3. Il testo del paper (10 stelle per cella, 1000 realizzazioni, soglia 0.9) non coincide con il notebook (3, 100, 0.6).

### Strategia di validazione
- **Livello A, "fedele al notebook"**: modalità di compatibilità che riproduce le scelte del notebook (parametri della tabella, 3 iterazioni fisse, bin dalla ROI, maschera sull'ultima iterazione). Confronto con il catalogo di riferimento:
  - numero di stelle con p > 0.8 entro il rumore Monte Carlo (il rerun differisce di 32 stelle);
  - correlazione per stella di p_phot e ΔE(B−V);
  - frazione di stelle classificate allo stesso modo con soglia 0.8.
- **Livello B, "corretto"**: con i fix (area del parallelo, membership aggiornate, cos(δ)) si documenta di quanto cambiano i risultati. Il default della libreria diventa la versione corretta solo con il tuo via libera.

### Risultati della validazione (Fase 1, libreria attuale)
Script: `uv run python validation/ngc6749.py [--seed N] [--parallel-side ARCSEC]`. Monte Carlo con 100 realizzazioni e parametri del run del paper; ~40 s per run.

| | Repo, area WFC3 163² (corretta) | Repo, area ACS 202² (come il run pubblicato) | Catalogo pubblicato |
|---|---|---|---|
| Iterazioni fino a convergenza | 3 | 3 | 3 |
| Stelle con p > 0.8 | 39 419 (seed 0) / 39 462 (seed 1) | **41 988** | 41 838 |
| Percentili 16/50/84 | 0.70 / 0.97 / 1.00 | 0.80 / 0.98 / 1.00 | 0.80 / 0.97 / 0.99 |
| Membri cinematici con p_phot > 0.8 | 62–63 % | 73 % | 61 % |
| Correlazione per stella della membership con il catalogo pubblicato | 0.80 | 0.81 | — |
| Stessa classificazione a 0.8 | 89 % | 91 % | — |
| Correlazione ΔE(B−V) con il catalogo pubblicato | 0.91 | 0.91 | — |

- **Rumore Monte Carlo sui dati reali** (seed 0 contro seed 1): correlazione 0.96, stessa classificazione nel 95 % delle stelle, differenza di 43 stelle sul conteggio p > 0.8.
- **Conclusione**: la repo riproduce le statistiche globali del run pubblicato (+0.4 % sul conteggio) **se usa l'area di ACS**. Questo conferma che il catalogo pubblicato è stato prodotto con il denominatore 202². Con l'area corretta del campo parallelo i membri con p > 0.8 scendono di circa il 6 % (−2 500 stelle).
- Le differenze per stella oltre il rumore Monte Carlo (91 % contro 95 %) si spiegano con l'evoluzione del codice dal notebook alla repo: costruzione degli anelli, bin della fiducial, maschera della soglia di correzione, membership non aggiornate.
- **Nota sulla fiducial del run pubblicato**: la ROI copre ~0.45 mag in ordinata e `ord_step` = 0.2, quindi la linea fiduciale ha solo 2 bin, cioè è una retta. Sui dati sintetici questa condizione riduce drasticamente il recupero del reddening; da valutare con un `ord_step` più fine.

**MCMC (per la fase 8)**: 50 walker, 10 000 step, burn-in 500, thin 20. Nel paper l'errore per stella è isotropo, nel codice anisotropo (ε_α, ε_δ). Il paper dichiara "6 free parameters" ma il modello ne ha 11.

## 5bis. Preset di estinzione per i filtri HST (A_λ/A_V, R_V = 3.1)

Set predefinito **"CCM + O'Donnell (stelle di turn-off)"**: Casagrande & VandenBerg (2014, MNRAS 444, 392, Tab. A1, ⟨R⟩/3.1, stelle di TO metal-poor); le lacune ACS sono riempite con Sirianni et al. (2005, PASP 117, 1049, Tab. 14, G2V, /3.1). Questa è la famiglia di leggi usata da PARSEC/CMD e HUGS.

| Strumento | Filtro | A_λ/A_V | Fonte |
|---|---|---|---|
| ACS/WFC | F435W | 1.325 | CV14 |
| ACS/WFC | F475W | 1.200 | CV14 |
| ACS/WFC | F555W | 1.038 | CV14 |
| ACS/WFC | F606W | 0.928 | CV14 (verificato: R = 2.876) |
| ACS/WFC | F625W | 0.851 | Sirianni G2V |
| ACS/WFC | F775W | 0.639 | Sirianni G2V |
| ACS/WFC | F814W | 0.608 | CV14 (verificato: R = 1.884) |
| ACS/WFC | F850LP | 0.479 | Sirianni G2V |
| WFC3/UVIS | F275W | ~1.94 (±5 %) | Fit PARSEC di Oliveira+2020 a 6000 K (CV14 lo esclude: troppo sensibile a Teff) |
| WFC3/UVIS | F336W | 1.661 | CV14 |
| WFC3/UVIS | F390W | 1.430 | CV14 |
| WFC3/UVIS | F438W | 1.334 | CV14 |
| WFC3/UVIS | F475W | 1.193 | CV14 |
| WFC3/UVIS | F555W | 1.056 | CV14 |
| WFC3/UVIS | F606W | 0.934 | CV14 |
| WFC3/UVIS | F814W | 0.612 | CV14 |
| WFC3/IR | F110W | 0.338 | CV14 |
| WFC3/IR | F160W | 0.205 | CV14 |

Set alternativo opzionale **"Fitzpatrick 99 (Schlafly & Finkbeiner 2011)"**, da non mescolare con il precedente. ACS: F606W 0.901, F814W 0.557.

**Avvertenze da mostrare nella GUI e nella documentazione:**
- I valori dipendono dalla SED: per F606W la variazione tra O5V e M0V è circa ±4 %.
- Assumono R_V = 3.1.
- Per la correzione differenziale conta soprattutto il **rapporto** tra i due filtri: A606/A814 vale 1.53 con CCM e 1.62 con F99, cioè la direzione del vettore di reddening cambia del ~15 %.

**Incongruenze trovate nel repository:**
- README e `boilerplate.py` usano `rband1=1.32, rband2=1.00`, che corrispondono a F438W/F555W, ma l'esempio è etichettato come B/V generico.
- `examples/run_photometric_membership.py` usa `rband1=3.1, rband2=2.5`, che sembrano rapporti A/E(B−V) e non A/A_V: poiché il codice moltiplica per 3.1, il fattore verrebbe applicato due volte.

## 5ter. Miglioramenti scientifici del core (approvati il 2026-11-30)

| Commit | Miglioramento | Effetto |
|---|---|---|
| `fix(membership)` densità | Densità del campo = N / area del parallelo (prima: cerchio circoscritto, area ×π/2) | `minstars` ora è davvero il numero atteso di stelle di campo per anello. Per NGC 6749 la geometria pubblicata (7 anelli) si ottiene con `minstars` = 1570 |
| `fix(dr)` vicini | Si esclude dai vicini solo la stella stessa, e solo se è di riferimento | Recupero del ΔE(B−V) sintetico: correlazione 0.728 → 0.752 (analitico), 0.727 → 0.759 (wkmeans) |
| `fix(regions)` bordi | Una stella sul bordo tra due celle viene contata una sola volta | Nessun effetto su NGC 6749 (nessun caso reale); robustezza per magnitudini arrotondate |
| `feat(membership)` griglie | `grid_realizations`: media su più griglie costruite dopo aver perturbato le stelle con il loro errore (default 1) | Sintetico, 10 griglie: purezza 0.925 → 0.961, AUC 0.917 → 0.948 |

**Qualità su NGC 6749 senza soglia.** Metrica: AUC con cui p_phot separa i membri cinematici (p_kin > 0.8, 1416 stelle) dai non membri (p_kin < 0.2, 636 stelle).

| Versione | AUC | p_phot medio dei membri PM | p_phot medio dei non membri PM | p > 0.8 |
|---|---|---|---|---|
| Catalogo pubblicato | 0.771 | 0.797 | 0.557 | 41 838 |
| Repo attuale, 1 griglia | 0.807 | 0.770 | 0.342 | ~39 450 |
| Repo attuale, 10 griglie | **0.83** | 0.755 | 0.355 | ~38 450 (percentili 0.69 / 0.94 / 0.99) |

## 5quater. Secondo giro di miglioramenti (approvati il 2026-11-30)

1. **Criterio di convergenza** ✅ (`fix(membership)` convergenza). La pipeline confronta la mediana di |ΔE stimato| (prima della soglia), convertita in spostamento di colore, con l'errore di colore mediano.
   - NGC 6749: 0.039 → 0.006 mag contro 0.026 mag, quindi sempre 3 iterazioni, ma ora perché il reddening ha davvero convergito.
   - Sintetico con reddening 4× più forte: 14 iterazioni invece di 3 e pendenza recuperata 0.51 → 0.85. Però la dispersione per stella cresce dopo ~6 iterazioni (rms 0.032 / 0.028 / 0.037 con 3 / 6 / 14 iterazioni).
2. **Soglia del 2σ** ✅ documentata come filtro del rumore fotometrico (docstring di `differential_reddening`). Il comportamento resta quello di prima. Vedi la proposta 6.
3. **Centro degli anelli** ✅ (`center`). NGC 6749 con il centro di letteratura (~13″ dal centro del catalogo): AUC 0.807 → 0.824.
4. **Default per la GUI** ✅ `PhotometricConfig.recommended()`: 10 griglie + metodo `analytical`. NGC 6749: AUC 0.838 (entrambi i seed), ~2 min.
5. **Filtro 10× della dilatazione**: confrontato con un prototipo "ad accrescimento". In quel prototipo solo le celle sotto il target si fondono, ciascuna con il vicino di densità più simile, e le celle già piene restano congelate. Risultato:
   - sintetico: equivalente (AUC 0.912 contro 0.909);
   - NGC 6749: **peggiore** (AUC 0.808 / 0.805 contro 0.824 / 0.819).
   - **Il filtro attuale resta.** Prototipo in scratchpad, non nel codice.

## 5quinquies. Nuove proposte (in attesa di consenso)

6. ✅ **Soglia di correzione per stella** (`feat(dr)`, default `threshold_mode="per_star"`, `threshold_sigma=2`). Una correzione viene applicata se supera 2 volte la propria incertezza (errore standard della mediana dei vicini, stimato con il MAD). `"global"` riproduce esattamente l'algoritmo precedente.
   - Sintetico con reddening forte: iterazioni 14/20 → 4/6, rms per stella del ΔE 0.037/0.046 → 0.018/0.021, correlazione con la mappa iniettata 0.82/0.80 → 0.96/0.94.
   - Reddening debole: equivalente.
   - NGC 6749: equivalente entro il rumore (AUC 0.815/0.822 contro 0.824/0.819).
7. ✅ **Rapporto 10× come parametro** (`max_merge_area_ratio`, default 10, `None` = nessun limite). Esplorazione dei valori su NGC 6749 (AUC sui membri PM, centro di letteratura, 2 seed):

   | Stelle per cella | 3 | 5 | 10 | 20 | nessun limite |
   |---|---|---|---|---|---|
   | 3 | 0.809 | 0.813 | 0.819 | 0.820 | 0.818 |
   | 10 | — | — | 0.793 | — | 0.770 |

   - Con 3 stelle per cella i valori da 10 in su sono equivalenti; con 10 stelle per cella il filtro conta (+0.023).
   - Sui dati sintetici: tutto entro il rumore.
   - Erosione ai bordi delle sequenze (p medio dei membri PM al centro meno ai bordi): ~0.20 per tutti i valori. È intrinseca e non dovuta al filtro, quindi è un buon banco di prova per la proposta 8.
8. **Binning di Cappellari & Copin (2003)** (bin accretion + regolarizzazione CVT, pensato per celle con statistica uniforme): esperimento da fare dopo la GUI, come opzione `which_voronoi="cc03"`. Metriche: AUC sui membri PM ed erosione ai bordi (oggi ~0.20).

## 6. Rischi e note

- PySide6 pesa ~200 MB: per questo è un extra opzionale. Licenza LGPL, compatibile con MIT per uso come dipendenza.
- Cambiare il generatore casuale nel metodo montecarlo cambia i valori puntuali (non la distribuzione): il test golden per quel caso è statistico.
- La CI (`publish.yml`) gira solo al rilascio e non esegue test; per AGENTS.md non viene toccata in questo lavoro.
- Ambiente locale: `uv run` ha segnalato "Access denied" rimuovendo `.venv/.../mgcs_pytools-0.3.0.dist-info` (probabilmente un processo tiene aperto il venv): da sistemare prima di iniziare.
- La versione è duplicata in `pyproject.toml`, `__init__.py` e `docs/source/conf.py`: piccolo task opzionale per leggerla da `importlib.metadata`.

## 7. Domande aperte

**Secondo giro (dopo la Fase 2):**
1. **Densità del campo**: oggi è N / (π r_max²), cioè il cerchio che circoscrive il campo parallelo; per un campo quadrato l'area è sovrastimata di ~π/2. Passiamo a N / `parallel_fov`? Cambierebbe solo il numero e la dimensione degli anelli, non il riscalamento delle stelle di campo.
2. **Punti della sezione 2g**: (a) il primo vicino viene scartato anche per le stelle che non sono di riferimento; (b) una stella sul bordo tra due celle viene contata in entrambe. Li correggiamo?
3. **Instabilità della griglia**: vale la pena esplorare la media su più realizzazioni della griglia, anche in una fase successiva?

**Primo giro:**

_(Le domande del primo giro sono state risolte: vedi tabella in sezione 1.)_

1. **Area del campo parallelo**: l'uso di 202² (ACS) invece di 163² (WFC3/UVIS) nel notebook è voluto o è un errore?
2. **Testo del paper e notebook**: quali valori sono quelli "veri", 10 / 1000 / 0.9 (testo) o 3 / 100 / 0.6 (notebook)? Va eventualmente segnalato un erratum?
3. **Percentili 0.69/0.94/1.00 e 75 %**: da quale run o con quale definizione sono stati calcolati? Il catalogo di riferimento dà 0.80/0.97/0.99 e 61 %.
4. **Default della libreria**: quali valori usiamo come default? Oppure default generici e un preset "NGC 6749 / paper II" a parte?
