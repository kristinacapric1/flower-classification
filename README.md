# Flower Classification (PyTorch)

Klasifikacija fotografija cveća u pet klasa — **bela rada (daisy), maslačak (dandelion), ruža (roses), suncokret (sunflowers) i lala (tulips)** — konvolucionim neuronskim mrežama u PyTorch-u.

Projekat obuhvata analizu i čišćenje skupa podataka u Jupyter svesci, poređenje **6 konfiguracija modela** petostrukom stratifikovanom unakrsnom validacijom (**30 obučavanja**), automatsko logovanje eksperimenata u **MLflow**, evidentiranje verzija biblioteka i procenu na **nezavisnom test skupu**.

Domaći zadatak iz predmeta *Veštačka inteligencija sa primenama*.

---

## Rezultati

**Petostruka unakrsna validacija** (razvojni skup, 3.116 fotografija; srednja vrednost ± std po foldovima):

| ID | Konfiguracija | Accuracy | Macro-F1 | Veličina | Inferencija (CPU) |
|---|---|---|---|---|---|
| CFG-1 | `cnn_3blocks_baseline` | 0,7147 ± 0,0137 | 0,7102 ± 0,0168 | 0,43 MB | 6,3 ms |
| CFG-2 | `cnn_4blocks_strong_aug` | 0,7067 ± 0,0418 | 0,7015 ± 0,0422 | 1,63 MB | 7,1 ms |
| CFG-3 | `resnet18_frozen` | 0,8707 ± 0,0089 | 0,8699 ± 0,0095 | 42,72 MB | 9,5 ms |
| **CFG-4** | **`resnet18_finetune`** | **0,9368 ± 0,0062** | **0,9362 ± 0,0067** | 42,72 MB | 9,6 ms |
| CFG-5 | `mobilenetv2_frozen` | 0,8883 ± 0,0131 | 0,8867 ± 0,0143 | 8,74 MB | 7,4 ms |
| CFG-6 | `mobilenetv2_finetune` | 0,9329 ± 0,0118 | 0,9322 ± 0,0123 | 8,74 MB | 7,3 ms |

**Nezavisni test skup** (550 fotografija, nije korišćen ni za obučavanje ni za izbor modela):

| ID | Macro-F1 (prosek 5 fold-modela) | Macro-F1 (ansambl 5 modela) | Macro AUC (ansambl) |
|---|---|---|---|
| CFG-1 | 0,7138 ± 0,0137 | 0,7208 | 0,9375 |
| CFG-2 | 0,7107 ± 0,0274 | 0,7284 | 0,9403 |
| CFG-3 | 0,8798 ± 0,0075 | 0,8901 | 0,9859 |
| CFG-4 | 0,9406 ± 0,0052 | 0,9554 | 0,9968 |
| CFG-5 | 0,9056 ± 0,0093 | 0,9135 | 0,9919 |
| CFG-6 | 0,9469 ± 0,0053 | 0,9571 | 0,9974 |

Najbolja konfiguracija po unakrsnoj validaciji je CFG-4 (ResNet18, fino podešavanje). Razlika prema CFG-6 (MobileNetV2) nije statistički značajna (upareni t-test, t = 1,07, p = 0,35), a na test skupu su dve konfiguracije praktično izjednačene; MobileNetV2 je oko 5 puta manji i brži. Najčešća greška je zamena ruže i lale.

**Optimizacija hiperparametara** — pretraga stope učenja za CFG-4 (isti foldovi i seed-ovi, `scripts/run_hparam_search.py`):

| Stopa učenja | Macro-F1 (5-fold CV) | Najbolja epoha | Napomena |
|---|---|---|---|
| 3·10⁻⁵ | 0,9294 ± 0,0041 | 9,8 | stabilno, ali niže u 4 od 5 foldova (p = 0,097) |
| **1·10⁻⁴** | **0,9362 ± 0,0067** | 9,4 | **izabrana vrednost — potvrđena pretragom** |
| 3·10⁻⁴ | 0,9295 ± 0,0222 | 11,8 | najbolji pojedinačni fold (0,9495), ali jedan fold nestabilan (0,8926), p = 0,53 |

Resursi u pretrazi: najveća RAM memorija procesa ≈ 1,0 GB, prosečno opterećenje CPU ≈ 590 % (≈ 6 od 12 logičkih jezgara).

Detaljne tabele: `artifacts/analysis/`, `artifacts/test_evaluation/`, `artifacts/hparam_search/`; grafikoni: `artifacts/figures/`.

---

## Struktura projekta

```
Flower_Classification_Project/
├── notebooks/
│   ├── 01_data_audit.ipynb          analiza, validacija i čišćenje skupa (izvršena)
│   └── 02_results_analysis.ipynb    poređenje konfiguracija, MLflow, ROC/PR, test (izvršena)
├── src/flower_classifier/
│   ├── audit.py       učitavanje, EXIF/RGB validacija, SHA-256 čišćenje, obeležja slika
│   ├── data.py        manifest, transformacije (augmentacija), Dataset i DataLoader
│   ├── configs.py     6 konfiguracija eksperimenata (CFG-1 … CFG-6)
│   ├── models.py      CustomCNN, ResNet18, MobileNetV2
│   ├── engine.py      obučavanje jednog folda, early stopping, metrike, MLflow
│   ├── analysis.py    tabele i grafikoni rezultata
│   ├── predict.py     učitavanje checkpoint-a i predviđanje
│   └── utils.py       seed, verzije biblioteka, hardver, Git commit
├── scripts/           komandne skripte (redosled ispod)
├── tests/             pytest testovi (podela podataka, arhitekture, analiza)
├── artifacts/         rezultati, logovi, tabele, grafikoni, environment.json
├── mlruns/            MLflow evidencija (45 pokretanja: 30 završnih + 10 pretraga + 5 probnih)
├── data/raw/          skup fotografija (nije u Git-u, preuzima se skriptom)
├── requirements.txt       opsezi verzija
└── requirements-lock.txt  tačne verzije okruženja (pip freeze)
```

U Git-u nisu težine modela (`*.pth`, ≈ 600 MB) ni fotografije; sve ostalo potrebno za proveru rezultata (logovi, metrike po epohi, predikcije, MLflow) jeste.

---

## Instalacija (Windows, PowerShell)

```powershell
git clone https://github.com/kristinacapric5/flower-classification.git
cd flower-classification

py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Za potpuno isto okruženje kao u eksperimentima: `python -m pip install -r requirements-lock.txt`
(Linux/macOS: `source .venv/bin/activate`).

> Windows: skripte koje pokreću obučavanje same postavljaju `PYTHONIOENCODING=utf-8` za podprocese; pri ručnom pokretanju `run_fold.py` u PowerShell-u preporučuje se `$env:PYTHONIOENCODING = "utf-8"` (inače ispis slova „đ“ može da prekine skriptu).

> Ako je `.venv` premešten u drugi folder, pomoćni programi (`pip.exe`, `jupyter.exe`) prestaju da rade. Zato se svi alati pokreću preko `python -m …` (npr. `python -m pip`, `python -m mlflow`, `python -m nbconvert`).

---

## Redosled pokretanja

| # | Komanda | Šta radi |
|---|---|---|
| 1 | `python scripts/download_data.py` | preuzima TensorFlow Flower Photos (3.670 fotografija) |
| 2 | `python scripts/download_weights.py` | preuzima ImageNet težine ResNet18 i MobileNetV2 (provera SHA-256) |
| 3 | `python scripts/audit_data.py` | inventar, dimenzije, SHA-256 duplikati → `artifacts/data_audit/` |
| 4 | `python scripts/prepare_dataset.py` | čišćenje (nečitljive datoteke, duplikati, konflikti oznaka) → `artifacts/data_preparation/` |
| 5 | `python scripts/create_splits.py` | 15 % nezavisni test + 5 stratifikovanih foldova (seed 42) → `artifacts/experiment_data/` |
| 6 | `python -m nbconvert --to notebook --execute --inplace notebooks/01_data_audit.ipynb` | analiza skupa, vizualizacije, provera reproduktivnosti čišćenja |
| 7 | `python scripts/save_environment.py` | verzije biblioteka, OS, hardver, Git commit → `artifacts/environment.json` |
| 8 | `python scripts/run_all_experiments.py` | 6 konfiguracija × 5 foldova, MLflow logovanje (≈ 7 h na CPU); `--resume` nastavlja prekinuto |
| 8a | `python scripts/run_hparam_search.py` | optimizacija hiperparametara: stopa učenja 3e-5 / 1e-4 / 3e-4 za ResNet18 fine-tune, isti foldovi i seed-ovi (≈ 3–4 h); `--resume`, `--summary-only` |
| 9 | `python scripts/analyze_results.py` | tabele i grafikoni iz sačuvanih rezultata → `artifacts/analysis/`, `artifacts/figures/results/` |
| 10 | `python scripts/evaluate_test.py` | evaluacija 30 modela i ansambala na 550 test fotografija → `artifacts/test_evaluation/` |
| 11 | `python -m nbconvert --to notebook --execute --inplace notebooks/02_results_analysis.ipynb` | sveska sa analizom rezultata |
| 12 | `python scripts/predict_image.py putanja/do/slike.jpg` | klasifikacija jedne fotografije |

Jedan fold jedne konfiguracije: `python scripts/run_fold.py --config resnet18_finetune --fold 1`

Koraci 9–12 ne zahtevaju ponovno obučavanje (koraci 10 i 12 zahtevaju lokalne `best_model.pth` datoteke).

---

## Aplikacija (Streamlit) i Docker kontejner

Aplikacija `app.py` učitava izabrani model (ResNet18 fine-tune, fold 1 — `artifacts/final_runs/resnet18_finetune/fold_1/best_model.pth`, jedini model koji je u repozitorijumu), primenjuje istu predobradu kao validacija (Resize 184 → CenterCrop 160 → ImageNet normalizacija) i prikazuje prepoznatu vrstu, pouzdanost i verovatnoće svih pet klasa. Ako je pouzdanost manja od 60 %, prikazuje upozorenje.

**Lokalno (bez Docker-a):**
```powershell
python -m streamlit run app.py
```

**Docker** (potreban Docker Desktop):
```powershell
docker build -t flower-classification:1.0 .
docker run --rm -p 8501:8501 --name flower-classification flower-classification:1.0
```
ili jednom komandom: `docker compose up --build`. Aplikacija je zatim dostupna na **http://localhost:8501**.

| Fajl | Namena |
|---|---|
| `Dockerfile` | `python:3.11-slim`, CPU PyTorch 2.15.0 / torchvision 0.29.2, Streamlit 1.68.0, model, ne-root korisnik, `HEALTHCHECK` |
| `.dockerignore` | u sliku ulaze samo aplikacija, tema i jedan model |
| `requirements-docker.txt` | biblioteke aplikacije sa tačnim verzijama |
| `docker-compose.yml` | pokretanje sa mapiranjem porta 8501 |
| `.streamlit/config.toml` | svetla tema u bojama projekta |

---

## MLflow

```powershell
python -m mlflow ui --backend-store-uri mlruns
```
Zatim u pregledaču otvoriti `http://127.0.0.1:5000` → eksperiment **Flower_Classification**.

Za svako obučavanje logovani su: hiperparametri, fold, seed, uređaj, broj parametara i veličina modela; po epohi gubitak i tačnost na obučavanju i validaciji, validacioni Macro-F1 i stopa učenja; završne metrike, vreme obučavanja i inferencije; artefakti (`training_history.csv`, `confusion_matrix.csv`, `classification_report.json`, `summary.json`). Nova pokretanja beleže i `environment.json` i tagove sa verzijama biblioteka.

---

## Eksperimentalni postupak (ukratko)

- **Čišćenje:** 3.670 → 3.666 fotografija (2 duplikata iste klase, 1 ista fotografija u klasama roses i tulips — obe kopije isključene).
- **Podela:** stratifikovano 15 % (550) nezavisni test; 3.116 razvojni skup u 5 stratifikovanih foldova (`StratifiedKFold`, `random_state=42`).
- **Ulaz:** 160 × 160 piksela, ImageNet normalizacija; augmentacija samo na obučavajućem delu.
- **Obučavanje:** AdamW, batch 32, najviše 15 epoha, `ReduceLROnPlateau` nad validacionim gubitkom (faktor 0,5, patience 2), early stopping po validacionom Macro-F1 (patience 4, min_delta 0,001); čuva se epoha sa najvećim Macro-F1.
- **Seed:** 42 za podelu podataka, 42 + broj folda za obučavanje (Python, NumPy, PyTorch).
- **Glavna metrika:** Macro-F1 (klase su umereno neuravnotežene).
- **Optimizacija hiperparametara:** (1) 6 konfiguracija koje variraju arhitekturu, prenos učenja, stopu učenja i augmentaciju; (2) pretraga stope učenja {3e-5, 1e-4, 3e-4} za najbolju konfiguraciju (`scripts/run_hparam_search.py`), uparena po foldovima.
- **Resursi:** vreme obučavanja i inferencije, veličina modela, broj parametara, a za nova pokretanja i najveća RAM memorija procesa i opterećenje CPU-a (po epohi, u MLflow-u i `summary.json`).

---

## Testovi

```powershell
python -m pytest
```
Proveravaju: veličinu i čistoću skupa, nepreklapanje razvojnog i test skupa, stratifikaciju i ponovljivost podele, broj parametara i oblik izlaza svih 6 arhitektura, i poklapanje zbirnih rezultata sa sačuvanim izlazima.

---

## Reproduktivnost

- fiksirani seed-ovi (`flower_classifier.utils.set_seed`);
- manifesti podele (`development_folds.csv`, `independent_test.csv`) sa SHA-256 otiscima;
- verzije biblioteka: `requirements-lock.txt` i `artifacts/environment.json` (Python 3.11.9, torch 2.15.0, torchvision 0.29.2, scikit-learn 1.9.1, MLflow 2.22.5);
- svi logovi i izlazi 30 pokretanja u `artifacts/final_runs` i `mlruns/`;
- Git istorija sa eksperimentalnim granama (`experiment/*`) spojenim u `main` sa `--no-ff`.

Obučavanje je izvedeno na CPU (Windows 11, AMD, 12 logičkih jezgara, 24 GB RAM). Ponovno obučavanje na drugoj platformi može dati neznatno drugačije vrednosti; analiza sačuvanih izlaza reprodukuje se tačno.

---

## Izvor podataka

TensorFlow Flower Photos — https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz (licenca u `data/raw/flower_photos/LICENSE.txt`, CC-BY 2.0).
