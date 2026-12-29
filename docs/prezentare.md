# Structura prezentării (10 min + demo 2-3 min)

Reguli prof: max 3-5 bullet-uri/slide, max 5-7 cuvinte/bullet, fiecare bullet lângă o
imagine/diagramă/tabel. Ce vorbești NU e scris pe slide — slide-ul și discursul se
completează. Mai jos: pe fiecare slide ai (A) ce scrii pe slide și (B) ce spui.

Partea tehnică (fără antreprenorial, conform cerinței finale).

---

## Slide 1 — Titlu
**Pe slide:**
- Detecție multi-label de boli oculare (ODIR-5K)
- Popa Iulia, Ghița Diana
- logo UPB / curs IA

**Ce spui:** „Proiectul nostru detectează automat boli oculare din imagini de fund de
ochi. Vă arăt problema, metoda și rezultatele, apoi un demo scurt.”

---

## Slide 2 — Problema
**Pe slide (lângă o imagine de fund de ochi):**
- 8 boli, o imagine → mai multe etichete
- Pre-screening: semnalăm cazurile suspecte
- Nu diagnostic final, nu triaj

**Ce spui:** „Un ochi poate avea mai multe boli deodată, deci e clasificare
multi-label. Scopul e să ajute medicul, semnalând cazurile suspecte. Nu e triaj — n-am
scor de severitate, deci detectăm boli, nu ordonăm după gravitate.”

---

## Slide 3 — Datele
**Pe slide (lângă graficul `class_balance.png`):**
- ODIR-5K: 6392 imagini, 3358 pacienți
- 8 clase, puternic dezechilibrate
- Normal/Diabet ~2000 vs Hipertensiune ~200

**Ce spui:** „Am folosit subsetul public ODIR-5K. Datele sunt dezechilibrate: unele
boli au de zece ori mai puține exemple. De asta am folosit o pierdere ponderată și
metrici care nu se lasă păcălite de dezechilibru.”

---

## Slide 4 — Ideea centrală: etichetare pe pacient vs pe ochi
**Pe slide (lângă exemplul pacientului 0: 2 ochi, 1 bolnav):**
- Eticheta oficială = pe pacient
- Dar modelul vede un singur ochi
- Ochi sănătos primește boala celuilalt = zgomot
- Soluția: etichetă pe ochi, din diagnostic

**Ce spui:** „Aici e contribuția noastră. Eticheta oficială descrie pacientul, din
amândoi ochii. Dar modelul vede o singură poză. Dacă poza e ochiul sănătos, dar
eticheta zice bolnav, îl învățăm greșit. Noi am reconstruit etichete pe ochi, din
diagnosticul fiecărui ochi.”

---

## Slide 5 — Metoda
**Pe slide (lângă o diagramă bloc: imagine → model → 8 ieșiri):**
- ResNet50 și MobileNetV2 (preantrenate)
- Frozen vs fine-tuning
- Split pe pacient (fără scurgere)
- 3 seed-uri, pierdere ponderată

**Ce spui:** „Am comparat două modele și două strategii de antrenare. Important:
împărțim datele pe pacient, ca cei doi ochi să nu ajungă și la antrenare și la test —
altfel rezultatele ar fi umflate. Rulăm fiecare de 3 ori, ca să fie credibil.”

---

## Slide 6 — Rezultate (tabel)
**Pe slide (tabelul cu scorul ODIR pe cele 8 configurații, câștigătorul evidențiat):**
- Fine-tuning bate frozen clar
- ResNet50 ≈ MobileNetV2
- Pe ochi > pe pacient (câștig mare)

**Ce spui:** „Trei concluzii. Fine-tuning câștigă mereu. Cele două modele sunt aproape
egale — deci MobileNet, mai mic, e suficient. Și cel mai mare câștig vine din
etichetarea pe ochi: scorul crește de la 0,58 la 0,66, mai mult decât diferența dintre
modele.”

---

## Slide 7 — Analiza erorilor
**Pe slide (lângă `confusion_per_class.png` sau `roc_curves.png`):**
- Bune: Normal, Diabet, Cataractă, Miopie
- Slabe: Hipertensiune, Altele (rare)
- Grad-CAM: modelul se uită unde trebuie

**Ce spui:** „Modelul merge bine pe bolile frecvente și cu semne clare, dar ratează
clasele rare — aceeași problemă semnalată în literatură. Grad-CAM arată că se
concentrează pe zone relevante medical, nu pe artefacte.”

---

## Slide 8 — Demo
**Pe slide:**
- Imagine de fund de ochi → boli prezise
- (demo live Gradio sau capturi)

**Ce spui:** „Vă arăt pe o imagine nouă: o dăm modelului, iar el întoarce bolile
detectate cu probabilitatea fiecăreia.” → rulezi demo-ul.

---

## Slide 9 — Concluzii și limite
**Pe slide:**
- Cea mai bună: ResNet50 + fine-tune + pe ochi (ODIR 0,66)
- Etichetele contează mai mult ca modelul
- Limite: date puține, clase rare, fără validare clinică

**Ce spui:** „Cea mai bună configurație dă scor ODIR 0,66. Lecția principală: cum
construiești etichetele contează mai mult decât ce model alegi. Limite: date puține,
clasele rare rămân grele, și n-am validare clinică.”

---

## Slide 10 — Mulțumiri / întrebări
**Pe slide:**
- Mulțumim! Întrebări?
- link GitHub

**Ce spui:** „Mulțumim. Codul și documentația sunt pe GitHub. Întrebări?”

---

## Sfaturi pentru prezentare
- Repetă cu voce tare, cronometrează (țintă: ~1 min/slide + 2-3 min demo).
- Împărțiți slide-urile între voi două (ex. Iulia 1-5, Diana 6-10).
- Pregătiți răspunsuri la întrebări probabile:
  - „De ce nu acuratețe simplă?” → înșală pe clase dezechilibrate.
  - „De ce split pe pacient?” → altfel scurgere de date, rezultate umflate.
  - „De ce ResNet50 finetune pe ochi la figuri?” → a avut cel mai bun scor ODIR.
  - „Ce e multi-label?” → un ochi poate avea mai multe boli, sigmoid nu softmax.
