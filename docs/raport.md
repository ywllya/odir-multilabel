# Detecție multi-label de boli oculare pe ODIR-5K

**Autori:** Popa Iulia, Ghița Diana
**Curs:** Inteligență Artificială — Proiect 3
**Cod sursă:** https://github.com/ywllya/odir-multilabel

> Document de lucru. Zonele marcate `[...]` se completează cu rezultatele reale
> din notebook. SOTA-ul se înlocuiește cu versiunea refăcută.

---

## 1. Problema (≈1 pagină)

### 1.1 Context și sarcină
Clasificarea multi-label a imaginilor de fund de ochi (fundus) în 8 categorii:
Normal (N), Diabet (D), Glaucom (G), Cataractă (C), AMD (A), Hipertensiune (H),
Miopie (M), Altele (O). Un ochi poate avea mai multe boli simultan, deci fiecare
imagine primește un vector de 8 etichete 0/1 (nu o singură clasă).

Sistemul funcționează ca **pre-screening**: semnalează medicului imaginile
suspecte, pentru a fi verificate cu prioritate.

> Notă de încadrare: proiectul **nu** este un triaj în sens strict (ierarhizare
> după gravitate), ci detecție multi-label a bolilor. Triajul real ar necesita
> un scor de severitate, pe care datasetul nu îl oferă.

### 1.2 Întrebarea de cercetare
Ce strategie de antrenare (backbone înghețat vs. fine-tuning complet, opțional de
la zero) și ce arhitectură (ResNet50 vs. MobileNetV2) dau cel mai bun **macro-F1**
și cea mai bună **balanced accuracy** pe ODIR-5K, cu clase dezechilibrate și calcul
limitat (Colab gratuit)?

### 1.3 Ce aducem în plus față de literatură
- **Split pe pacient**: cei doi ochi ai aceluiași pacient nu ajung niciodată și în
  train, și în test (altfel apare scurgere de date și rezultate umflate).
- **Dublă etichetare**: comparăm eticheta oficială ODIR (pe pacient) cu una
  reconstruită de noi (pe ochi), arătând că prima introduce zgomot pentru un model
  care vede o singură imagine.
- **Protocol comun**: aceeași împărțire, aceleași metrici, mai multe seed-uri,
  pentru toate combinațiile.

---

## 2. Starea artei — SOTA (≈2 pagini)

> Se înlocuiește cu versiunea refăcută (încadrare corectă: detecție multi-label,
> nu triaj). Structură: întrebare și criterii, căutare reproductibilă, tabel
> comparativ, sinteză. Lucrări: Li et al. 2021, Bhati et al. 2022 (DKCNet),
> Karthikayan et al. 2024, Chłopowiec et al. 2023, Raghu et al. 2019 (Transfusion),
> Zhou et al. 2023 (RETFound). Vezi documentul SOTA separat.

---

## 3. Metodologie (≈5 pagini)

### 3.1 Datele
- Sursa: ODIR-5K (Kaggle, `andrewmvd/ocular-disease-recognition-odir5k`),
  folderul `preprocessed_images` + `full_df.csv`.
- 3358 pacienți, 6392 imagini folosibile (3034 pacienți cu ambii ochi, 324 cu un
  singur ochi valid). Restul până la dublul pacienților lipsesc din folder.
- Imagini redimensionate la 224×224, normalizate cu statisticile ImageNet.

### 3.2 Cele două etichetări (contribuție)
- **Pe pacient (`y_patient`)**: etichetele oficiale ODIR (coloanele N..O),
  construite din ambii ochi. Un ochi sănătos poate purta boala celuilalt ochi.
- **Pe ochi (`y_eye`)**: reconstruite de noi din textul de diagnostic al fiecărui
  ochi (`Left/Right-Diagnostic Keywords`), prin reguli de mapare cuvinte-cheie →
  cele 8 clase (orice retinopatie diabetică/laser → D, cataract → C, glaucoma → G,
  age-related macular degeneration → A, hypertensive → H, myopia/myopic → M,
  normal fundus → N, restul de anomalii → O).

**Distribuția claselor** (figura `class_balance.png`): diferența dintre cele două
etichetări cuantifică zgomotul introdus de etichetarea pe pacient.

| Clasă | Pe pacient | Pe ochi |
|---|---|---|
| Normal | 2101 | 2874 |
| Diabet | 2123 | 1671 |
| Glaucom | 397 | 313 |
| Cataractă | 402 | 301 |
| AMD | 319 | 279 |
| Hipertensiune | 203 | 192 |
| Miopie | 306 | 256 |
| Altele | 1588 | 916 |

Datasetul e puternic dezechilibrat (Normal/Diabet ~2000 vs. Hipertensiune ~200).

### 3.3 Împărțirea pe pacient (anti-scurgere)
Împărțim lista de pacienți unici (amestecată reproductibil cu un seed) în
70% train / 15% validare / 15% test. Toate imaginile unui pacient merg în același
set. Verificăm explicit că niciun pacient nu apare în două seturi.

### 3.4 Modele și strategii de antrenare
Arhitecturi: **ResNet50** și **MobileNetV2** (ambele cu ultimul strat înlocuit cu
8 ieșiri). Strategii:
- **Frozen**: backbone înghețat, antrenăm doar ultimul strat.
- **Fine-tuning**: pornim de la greutăți ImageNet, antrenăm toată rețeaua.
- (opțional) **Scratch**: de la zero, inițializare aleatoare.

### 3.5 Tratarea dezechilibrului
Pierdere `BCEWithLogitsLoss` cu `pos_weight` per clasă = (nr. negative)/(nr. pozitive)
pe train. Clasele rare contează mai mult, ca modelul să nu le ignore.

### 3.6 Protocol experimental
- Combinații: 2 etichetări × 2 arhitecturi × 2 strategii = 8, fiecare × 3 seed-uri
  (42, 1, 2) = 24 de antrenări.
- Optimizator Adam, lr 1e-4, weight decay 1e-4, batch 32, 15 epoci.
- Predicție multi-label: sigmoid pe fiecare ieșire, prag 0.5.

### 3.7 Metrici
macro-F1, balanced accuracy, AUC și kappa (mediate pe cele 8 clase), plus scorul
final ODIR = media (kappa, F1, AUC), pentru comparabilitate cu Li et al. Acuratețea
simplă nu e folosită ca metrică principală (induce în eroare pe clase dezechilibrate).

---

## 4. Rezultate (≈2 pagini)

### 4.1 Tabel comparativ (medie ± deviație pe seed-uri)

> Se completează din `results_summary.csv` (celula 10 a notebook-ului îl generează).
> Prima linie e deja completată din rezultatele parțiale (3 seed-uri), ca model de
> format. Restul se completează identic, mutând numerele mean ± std din CSV.

| Etichetare | Arhitectură | Strategie | macro-F1 | Balanced acc | AUC | Kappa | Scor ODIR |
|---|---|---|---|---|---|---|---|
| pe pacient | ResNet50 | frozen | 0,379 ± 0,003 | 0,711 ± 0,009 | 0,766 ± 0,008 | 0,233 ± 0,006 | 0,460 ± 0,004 |
| pe pacient | ResNet50 | finetune | [...] | [...] | [...] | [...] | [...] |
| pe pacient | MobileNetV2 | frozen | [...] | [...] | [...] | [...] | [...] |
| pe pacient | MobileNetV2 | finetune | [...] | [...] | [...] | [...] | [...] |
| pe ochi | ResNet50 | frozen | [...] | [...] | [...] | [...] | [...] |
| pe ochi | ResNet50 | finetune | [...] | [...] | [...] | [...] | [...] |
| pe ochi | MobileNetV2 | frozen | [...] | [...] | [...] | [...] | [...] |
| pe ochi | MobileNetV2 | finetune | [...] | [...] | [...] | [...] | [...] |

### 4.2 Observații (se scriu după ce avem numerele)
- Care strategie câștigă (frozen vs finetune)? [...]
- Care arhitectură câștigă (ResNet50 vs MobileNetV2)? [...]
- Pe ochi vs pe pacient: cum diferă rezultatele și de ce? [...]
- Analiza erorilor: la ce clase greșește modelul (matrice de confuzie)? [...]

### 4.3 Figuri
- `class_balance.png` — distribuția claselor
- matrice de confuzie per clasă (de adăugat)
- curbe ROC (de adăugat)
- Grad-CAM: unde se uită modelul (de adăugat)

---

## 5. Concluzii (≈1 pagină)

- Răspunsul la întrebarea de cercetare: cea mai bună combinație e [...].
- Ce confirmă/infirmă ipotezele din SOTA: [...]
- Limite: dataset mic și dezechilibrat; etichetare pe ochi reconstruită din text
  (poate conține erori); fără validare clinică.
- Direcții viitoare: oversampling vs. pierdere ponderată; model fundație (RETFound);
  scor de severitate pentru triaj real.
