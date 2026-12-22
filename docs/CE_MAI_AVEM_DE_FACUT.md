# Ce mai avem de făcut — ghid pentru Iulia & Diana

Stare la zi: codul rulează, SOTA e gata, raportul e schelet complet. Mai jos, pașii
rămași până la predare, în ordine.

---

## 1. Termină rularea experimentelor (Iulia, în Colab)
- Lasă **celula 9** să ruleze până la capăt (24 de antrenări). Se salvează automat în
  `results_raw.csv` după fiecare, deci nu pierzi nimic dacă te deconectează.
- Dacă te deconectează la jumătate: redeschide, rulează celulele de sus (date, split,
  model), apoi **sari peste combinațiile deja făcute** editând listele din celula 9
  (ex. scoți seed-urile deja rulate), ca să continui de unde ai rămas.
- Rulează **celula 10** → generează `results_summary.csv` (media ± deviație).
- **Descarcă** `results_raw.csv` și `results_summary.csv` (panoul din stânga Colab →
  click dreapta → Download). Sunt rezultatele voastre.

## 2. Generează figurile + demo (Iulia, în Colab)
- Rulează **secțiunea 11** din notebook (după experimente). Produce:
  - `class_balance.png` — distribuția claselor (deja de la celula 6)
  - `roc_curves.png` — curbe ROC
  - `confusion_per_class.png` — matrice de confuzie per clasă
  - `gradcam_example.png` — unde se uită modelul
  - demo text: imagine → boli prezise
- Descarcă toate `.png`-urile (intră în raport).
- Pentru **demo live** la prezentare: decomentează celula Gradio (11.6) → îți dă un link
  web unde urci o poză și vezi predicția.

## 3. Completează tabelul de rezultate în raport (împreună)
- Deschide `docs/raport.md`, secțiunea 4.1.
- Prima linie (ResNet50/frozen/pe pacient) e deja completată ca model.
- Completează restul liniilor din `results_summary.csv`: pentru fiecare combinație,
  pune `mean ± std` la fiecare metrică.

## 4. Scrie observațiile și concluziile (împreună)
În `docs/raport.md`, secțiunile 4.2 și 5, răspundeți din tabel:
- Care strategie câștigă: frozen vs. finetune? (așteptare: finetune mai bun)
- Care arhitectură: ResNet50 vs. MobileNetV2?
- Pe ochi vs. pe pacient: ce diferă? (poanta voastră academică)
- La ce clase greșește modelul (din raportul per-clasă / matricea de confuzie)?
  Așteptare: clasele rare (Hipertensiune, Altele) ies slab.

## 5. Transformă raportul în PDF (~10 pagini)
- `docs/sota.md` (2 pagini) + `docs/raport.md` (restul) = documentația.
- Le poți lipi într-un Google Docs / Word, adăuga figurile, și exporta PDF.
- SOTA-ul se pune ca secțiunea 2 a raportului (sau ca anexă, cum cere profu').

## 6. Fă prezentarea (~10 min + demo 2-3 min)
Structură cerută de prof (axată pe tehnic):
- 1 slide: problema (detecție multi-label, NU triaj — am reîncadrat)
- metodologie: date, split pe pacient, dubla etichetare, modele, metrici
- rezultate: tabelul + figurile (ROC, confuzie, Grad-CAM)
- demo: Gradio live sau capturi pre-înregistrate
- Reguli prof: max 3-5 bullet-uri/slide, max 5-7 cuvinte/bullet, discursul ≠ ce scrie
  pe slide.

## 7. Verificări finale pe Git
- Codul (`notebooks/colab_run.ipynb`), `requirements.txt`, documentația (PDF) —
  toate pe repo: https://github.com/ywllya/odir-multilabel
- Adaug-o pe Diana ca collaborator: Settings → Collaborators → username-ul ei.
- Regenerează tokenul Kaggle (Settings → API) după ce termini, de siguranță.

---

## Reîncadrarea „triaj → detecție multi-label”
De refăcut și în pitch-ul/slide-urile din S5 (la final): proiectul **detectează boli
multi-label**, nu face triaj (triajul ar cere scor de severitate). Menționați triajul
doar ca aplicație viitoare posibilă.
