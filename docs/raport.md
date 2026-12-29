# Detecție multi-label de boli oculare pe ODIR-5K

**Autori:** Popa Iulia, Ghița Diana
**Curs:** Inteligență Artificială — Proiect 3
**Cod sursă:** https://github.com/ywllya/odir-multilabel

---

## 1. Problema

### 1.1 Context și motivație
Bolile oculare precum retinopatia diabetică, glaucomul, cataracta sau degenerescența
maculară legată de vârstă (AMD) sunt printre principalele cauze de pierdere a vederii
la nivel mondial. Multe dintre ele pot fi oprite dacă sunt depistate devreme, însă
numărul de oftalmologi este mult mai mic decât cel al pacienților, iar examinarea
manuală a imaginilor de fund de ochi este lentă și depinde de experiența medicului.
Un sistem automat care analizează imaginile și semnalează cazurile suspecte ar putea
reduce din această povară, lăsând medicul să se concentreze pe cazurile incerte.

### 1.2 Sarcina
Rezolvăm o problemă de **clasificare multi-label** a imaginilor de fund de ochi
(fundus) în 8 categorii: Normal (N), Diabet (D), Glaucom (G), Cataractă (C), AMD (A),
Hipertensiune (H), Miopie (M) și Altele (O). Spre deosebire de clasificarea obișnuită,
unde fiecare imagine primește o singură etichetă, aici un ochi poate avea mai multe
boli în același timp (de exemplu diabet și glaucom). De aceea fiecare imagine primește
un vector de 8 valori 0/1, câte una pentru fiecare boală (1 = prezentă, 0 = absentă),
iar modelul decide independent, pentru fiecare dintre cele 8 clase, dacă boala este
sau nu prezentă.

Sistemul funcționează ca **pre-screening**: nu pune diagnosticul final, ci semnalează
medicului imaginile suspecte, pentru a fi verificate cu prioritate. Precizăm că
proiectul nu este un triaj în sens strict (ierarhizarea cazurilor după gravitate), ci
o detecție multi-label a bolilor; un triaj propriu-zis ar avea nevoie de un scor de
severitate, pe care datasetul nu îl oferă. Această delimitare este importantă pentru a
nu promite mai mult decât demonstrează rezultatele.

### 1.3 Stakeholderi
Un astfel de sistem ar afecta mai mulți actori: **medicul oftalmolog** (câștigă timp,
verifică întâi cazurile semnalate), **pacientul** (diagnostic mai rapid când e grav),
și **clinica** (mai multe examinări pe zi). Pentru toți, costul cel mai mare îl au
alarmele false și, mai ales, cazurile ratate (un bolnav declarat sănătos), ceea ce
justifică alegerea unor metrici care tratează corect clasele rare (secțiunea 3.7).

### 1.4 Întrebarea de cercetare
Ne-am propus să răspundem la o întrebare practică, potrivită pentru resurse limitate
(un GPU gratuit pe Google Colab): ce strategie de antrenare (backbone înghețat vs.
fine-tuning complet) și ce arhitectură (ResNet50 vs. MobileNetV2) dau cel mai bun
macro-F1 și cea mai bună balanced accuracy pe ODIR-5K, în condiții de clase
dezechilibrate? Pe parcurs a apărut o a doua întrebare, legată de date: cât de mult
contează felul în care sunt construite etichetele (la nivel de pacient vs. la nivel
de ochi)?

### 1.5 Ce aducem în plus față de literatură
După analiza lucrărilor din starea artei (secțiunea 2), am identificat trei lipsuri pe
care proiectul nostru le acoperă:

- **Split pe pacient.** În ODIR-5K fiecare pacient are doi ochi. Dacă cei doi ochi
  ajung unul la antrenare și celălalt la test, modelul poate recunoaște pacientul în
  loc de boală, iar rezultatele ies umflate (scurgere de date). Noi împărțim datele pe
  pacient, nu pe imagine. Unele lucrări nu precizează clar dacă fac acest lucru.
- **Dublă etichetare.** Comparăm eticheta oficială ODIR (construită la nivel de
  pacient) cu una reconstruită de noi la nivel de ochi, și arătăm cu cifre că prima
  introduce zgomot pentru un model care vede o singură imagine.
- **Protocol comun și reproductibil.** Toate combinațiile sunt testate la fel: aceeași
  împărțire, aceleași metrici, trei rulări cu seed-uri diferite și deviație raportată.
  Astfel evităm concluziile trase dintr-o singură rulare, care pot fi întâmplătoare.

---

## 2. Starea artei — SOTA

Această secțiune este documentul SOTA (vezi `docs/sota.md`), inserat aici integral
în versiunea finală a PDF-ului.

---

## 3. Metodologie

### 3.1 Datele
Am folosit setul ODIR-5K în varianta publică de pe Kaggle
(`andrewmvd/ocular-disease-recognition-odir5k`), din care am luat folderul
`preprocessed_images` (imaginile deja redimensionate) și fișierul `full_df.csv` (un
rând per imagine, cu ID-ul pacientului, numele fișierului, vârsta, sexul, cele 8
etichete 0/1 la nivel de pacient și textul de diagnostic pentru fiecare ochi).

Setul oficial ODIR conține 10.000 de imagini de la 5.000 de pacienți, însă etichetele
pentru partea de test a competiției nu sunt publice (au rămas pe serverul concursului,
acum închis). De aceea lucrăm, ca și alte studii recente, doar cu partea publică. După
ce am păstrat doar imaginile care există efectiv pe disc, am rămas cu **6392 de imagini
de la 3358 de pacienți**: 3034 de pacienți au ambele imagini (ochi stâng + drept), iar
324 au doar una validă (câteva imagini lipsesc din folder). De aceea numărul de imagini
nu este exact dublul numărului de pacienți.

Toate imaginile sunt redimensionate la **224×224 pixeli**, dimensiunea pe care o cer la
intrare ResNet50 și MobileNetV2, și normalizate cu mediile și deviațiile standard ale
setului ImageNet. Normalizarea cu aceste valori este necesară pentru că modelele pe
care le folosim au fost preantrenate pe ImageNet; ca să putem folosi ce au învățat deja,
le dăm imaginile în același format statistic.

### 3.2 Cele două etichetări: pe pacient vs. pe ochi (contribuția principală)

**Problema din date.** În ODIR-5K, etichetele oficiale (coloanele N, D, G, C, A, H,
M, O din `full_df.csv`) sunt date **la nivel de pacient**: ele descriu starea
pacientului, combinând informația din ambii ochi. Dar fiecare rând are și o singură
imagine (un ochi) în coloana `filename`. Apare astfel o nepotrivire: imaginea arată
un singur ochi, iar eticheta descrie pacientul întreg.

Concret, în primul rând din dataset, pacientul 0 are cataractă la ochiul stâng și
ochiul drept normal; imaginea din rând este `0_right.jpg` (ochiul drept, sănătos),
dar eticheta de pacient poate purta și bolile ochiului stâng. Pentru un model care
primește o singură imagine, asta înseamnă semnal greșit: i se arată un ochi sănătos
cu o etichetă de boală. Numim acest fenomen **zgomot de etichetare**.

**Soluția propusă.** Reconstruim o a doua etichetare, **la nivel de ochi**. Pentru
fiecare imagine identificăm ochiul (stânga/dreapta, din numele fișierului) și luăm
diagnosticul **acelui** ochi din textul medicului (`Left-Diagnostic Keywords`,
respectiv `Right-Diagnostic Keywords`). Transformăm textul liber în cele 8 clase
printr-un set de reguli de mapare pe cuvinte-cheie:

| Clasă | Cuvinte-cheie din diagnostic |
|---|---|
| D (Diabet) | orice `retinopathy` diabetică, `diabetic`, `laser`, `photocoagulation` |
| G (Glaucom) | `glaucoma`, `suspected glaucoma` |
| C (Cataractă) | `cataract` |
| A (AMD) | `age-related macular degeneration` (dry/wet) |
| H (Hipertensiune) | `hypertensive retinopathy` |
| M (Miopie) | `pathological myopia`, `myopia`, `myopic` |
| N (Normal) | `normal fundus` |
| O (Altele) | drusen, epiretinal membrane, vein occlusion, lens dust etc. |

Astfel, în etichetarea pe ochi, imaginea și eticheta descriu **același ochi**, fără
zgomotul din eticheta pe pacient. Ideea de a deriva etichete pe ochi din diagnostic
apare și la Bhati et al. (2022), ceea ce susține alegerea noastră.

**Cât de mult diferă cele două etichetări.** Figura `class_balance.png` arată
distribuția claselor sub fiecare etichetare. Diferențele cuantifică direct zgomotul:
la etichetarea pe ochi apar mai multe imagini „Normal” (ochii sănătoși nu mai
moștenesc boala celuilalt ochi) și mai puține la bolile care erau „împrumutate”.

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

Se observă efectul zgomotului: „Normal” crește de la 2101 la 2874 imagini (cu ~770 mai
mulți ochi sănătoși recunoscuți ca atare), iar „Diabet” și „Altele” scad vizibil (ex.
Altele 1588 → 916). Cu alte cuvinte, eticheta pe pacient atribuia boli unor ochi care,
luați individual, sunt normali. Datasetul rămâne puternic dezechilibrat sub ambele
etichetări (Normal/Diabet ~2000 vs. Hipertensiune ~200), ceea ce motivează folosirea
unei pierderi ponderate (secțiunea 3.5).

### 3.3 Împărțirea pe pacient (anti-scurgere)
Datele se împart în trei seturi: **antrenare (70%)**, unde modelul învață,
**validare (15%)**, pe care verificăm comportamentul în timpul antrenării, și
**test (15%)**, pe care modelul nu îl vede niciodată în timpul antrenării și pe care
măsurăm performanța finală.

Împărțirea se face pe **pacient**, nu pe imagine. Luăm lista de pacienți unici, o
amestecăm reproductibil (cu un seed fix, ca rezultatul să poată fi refăcut identic) și
o tăiem în cele trei proporții. Toate imaginile unui pacient (ambii ochi) ajung astfel
în același set. Motivul este evitarea **scurgerii de date**: cei doi ochi ai aceleiași
persoane seamănă mult (aceeași persoană, aceeași cameră, adesea aceleași boli), așa că
dacă un ochi ar fi la antrenare și celălalt la test, modelul ar putea recunoaște
pacientul în loc să învețe boala, iar scorurile de test ar fi artificial de mari.
Pentru siguranță, codul verifică explicit (printr-o aserțiune) că niciun pacient nu
apare simultan în două seturi.

### 3.4 Modele și strategii de antrenare
Am comparat două arhitecturi preantrenate pe ImageNet: **ResNet50** (model mare, cu
circa 25 de milioane de parametri) și **MobileNetV2** (model mult mai mic și mai rapid,
circa 3 milioane de parametri, gândit pentru dispozitive cu resurse limitate). Pentru
ambele am înlocuit ultimul strat de clasificare (antrenat inițial să recunoască 1000 de
obiecte din ImageNet) cu un strat nou, cu 8 ieșiri, câte una pentru fiecare boală.

Pentru fiecare arhitectură am testat două strategii de antrenare:
- **Backbone înghețat (frozen):** blocăm toate straturile preantrenate și antrenăm doar
  stratul nou de 8 ieșiri. Este rapid și stabil, dar modelul nu se adaptează la
  particularitățile imaginilor de fund de ochi.
- **Fine-tuning complet:** pornim de la greutățile ImageNet și lăsăm toată rețeaua să se
  ajusteze pe imaginile noastre. Costă mai mult timp de calcul, dar permite o adaptare
  mai bună la domeniul medical.

### 3.5 Tratarea dezechilibrului de clase
Setul este puternic dezechilibrat (clasele frecvente au ~2000 de imagini, cele rare
~200). Fără nicio măsură, un model poate obține scoruri bune pur și simplu ignorând
clasele rare — ceea ce este inacceptabil într-un context medical, unde tocmai cazurile
rare contează. Pentru a contracara, folosim funcția de pierdere `BCEWithLogitsLoss`
(potrivită pentru clasificare multi-label, unde fiecare clasă este judecată independent
printr-o funcție sigmoid, nu softmax), cu o **pondere per clasă** egală cu raportul
dintre numărul de exemple negative și cel de exemple pozitive din setul de antrenare.
Astfel, greșelile pe clasele rare „costă” mai mult, iar modelul este stimulat să nu le
ignore.

### 3.6 Protocol experimental
Am testat toate combinațiile de factori studiați: 2 etichetări (pe pacient, pe ochi) ×
2 arhitecturi (ResNet50, MobileNetV2) × 2 strategii (frozen, fine-tuning) = 8
configurații. Fiecare configurație a fost antrenată de 3 ori, cu seed-uri diferite
(42, 1, 2), rezultând 24 de antrenări în total. Raportăm media și deviația standard pe
cele 3 rulări, pentru a arăta că rezultatele sunt stabile și nu întâmplătoare.

Setările de antrenare au fost aceleași pentru toate configurațiile: optimizator Adam,
rată de învățare 1e-4, weight decay 1e-4, dimensiunea batch-ului 32, 15 epoci. La
intrarea în antrenare aplicăm augmentări ușoare pe setul de antrenare (oglindire
orizontală și o mică rotație), pentru ca modelul să nu memoreze imaginile exact.
Predicția fiind multi-label, aplicăm o funcție sigmoid pe fiecare dintre cele 8 ieșiri
și considerăm boala prezentă dacă probabilitatea depășește pragul de 0,5.

### 3.7 Metrici de evaluare
Pe clase dezechilibrate, acuratețea simplă înșală: un model care prezice mereu „fără
boala rară” poate avea acuratețe mare, fiind în același timp inutil (nu depistează
cazurile rare). De aceea **nu folosim acuratețea simplă** ca metrică principală, ci un
set de metrici care tratează corect toate clasele:

- **macro-F1** — media F1-score-ului pe cele 8 clase, tratate egal (metrica noastră
  principală). F1 este media armonică dintre precizie (din câte cazuri prezise ca
  pozitive, câte sunt corecte) și recall (din câte cazuri pozitive reale, câte sunt
  prinse); e mare doar când ambele sunt mari.
- **balanced accuracy** — acuratețe corectată pentru dezechilibru, mediată pe clase.
- **AUC** — aria sub curba ROC, măsoară cât de bine separă modelul bolnav de sănătos
  pentru fiecare boală (0,5 = la întâmplare, 1 = perfect).
- **kappa** (Cohen) — gradul de acord cu etichetele reale, corectat pentru acordul
  obținut din întâmplare.
- **scorul final ODIR** — media celor trei (kappa, F1, AUC), scorul oficial al
  competiției ODIR, pe care îl raportăm pentru comparabilitate cu literatura.

Toate metricile per clasă sunt mediate pe cele 8 clase, iar apoi mediate pe cele 3
seed-uri.

---

## 4. Rezultate

Prezentăm întâi tabelul cu toate cele 8 configurații (secțiunea 4.1), apoi comentăm pe
rând cei trei factori studiați — strategia, arhitectura și tipul de etichetare — și
analiza erorilor (4.2), și în final figurile de suport (4.3). Figurile detaliate (curbe
ROC, matrice de confuzie, Grad-CAM) sunt generate pentru configurația cu cel mai bun
scor ODIR din tabel, și anume ResNet50 cu fine-tuning pe etichetare pe ochi.

### 4.1 Tabel comparativ (medie ± deviație pe seed-uri)

Fiecare valoare este media pe 3 seed-uri (42, 1, 2) ± deviația standard, calculată pe
setul de test (împărțire pe pacient). Valorile îngroșate marchează cea mai bună
configurație.

| Etichetare | Arhitectură | Strategie | macro-F1 | Balanced acc | AUC | Kappa | Scor ODIR |
|---|---|---|---|---|---|---|---|
| pe pacient | ResNet50 | frozen | 0,377 ± 0,005 | 0,711 ± 0,010 | 0,767 ± 0,007 | 0,233 ± 0,006 | 0,459 ± 0,004 |
| pe pacient | ResNet50 | finetune | 0,518 ± 0,014 | 0,721 ± 0,019 | 0,796 ± 0,014 | 0,416 ± 0,015 | 0,577 ± 0,013 |
| pe pacient | MobileNetV2 | frozen | 0,387 ± 0,017 | 0,718 ± 0,014 | 0,775 ± 0,012 | 0,248 ± 0,019 | 0,470 ± 0,016 |
| pe pacient | MobileNetV2 | finetune | 0,502 ± 0,009 | 0,726 ± 0,004 | 0,792 ± 0,006 | 0,393 ± 0,011 | 0,562 ± 0,007 |
| pe ochi | ResNet50 | frozen | 0,379 ± 0,004 | 0,741 ± 0,007 | 0,800 ± 0,006 | 0,255 ± 0,001 | 0,478 ± 0,001 |
| pe ochi | ResNet50 | finetune | 0,596 ± 0,004 | 0,778 ± 0,003 | 0,862 ± 0,009 | 0,522 ± 0,006 | 0,660 ± 0,006 |
| pe ochi | MobileNetV2 | frozen | 0,400 ± 0,012 | 0,753 ± 0,011 | 0,811 ± 0,009 | 0,281 ± 0,016 | 0,497 ± 0,012 |
| pe ochi | MobileNetV2 | finetune | 0,568 ± 0,013 | 0,774 ± 0,010 | 0,849 ± 0,010 | 0,487 ± 0,014 | 0,635 ± 0,012 |

### 4.2 Observații

**Strategia de antrenare (frozen vs. fine-tuning).** Fine-tuning-ul complet depășește
clar backbone-ul înghețat, la ambele arhitecturi. Pe etichetarea pe pacient, macro-F1
crește de la 0,38 la 0,51 (ResNet50) și de la 0,39 la 0,50 (MobileNetV2), iar kappa
aproape se dublează (0,23 → 0,42). Scorul ODIR urcă cu ~0,10. Rezultatul confirmă
ipoteza din SOTA: cu date puține, adaptarea tuturor straturilor din greutăți ImageNet
ajută mai mult decât antrenarea doar a ultimului strat.

**Arhitectura (ResNet50 vs. MobileNetV2).** Cele două sunt foarte apropiate. La
fine-tuning, ResNet50 e ușor mai bun (scor ODIR 0,577 vs. 0,562), dar diferența e în
limita deviațiilor. Observația e relevantă practic: MobileNetV2 are de câteva ori mai
puțini parametri, deci oferă aproape aceeași performanță la un cost de calcul mult mai
mic — important pentru contextul „Colab gratuit”. Se aliniază cu concluzia din
Raghu et al. (modelele mici ating performanță comparabilă).

**Balanced accuracy.** Rămâne în jur de 0,71–0,73 în toate configurațiile, puțin
sensibilă la strategie. Spre deosebire de macro-F1 și kappa (care cresc la fine-tuning),
balanced accuracy nu discriminează la fel de bine între configurații aici.

**Etichetare pe ochi vs. pe pacient (rezultatul principal).** Etichetarea pe ochi
depășește clar eticheta oficială pe pacient, la **ambele** arhitecturi și la ambele
strategii. La ResNet50 cu fine-tuning, trecerea de la pacient la ochi crește macro-F1
de la 0,518 la 0,596, AUC de la 0,796 la 0,862, kappa de la 0,416 la 0,522, iar scorul
ODIR de la 0,577 la 0,660 (+0,08). Aceeași tendință apare la MobileNetV2 cu fine-tuning
(scor ODIR 0,562 → 0,635) și chiar la backbone înghețat (ex. AUC 0,767 → 0,800 la
ResNet50). Rezultatul confirmă, cu cifre și pe 3 seed-uri, ipoteza noastră: eticheta
oficială pe pacient introduce zgomot pentru un model care vede o singură imagine, iar
etichetarea pe ochi, mai curată, este mai ușor de învățat. Câștigul de ~0,06–0,08 la
scorul ODIR este mai mare decât diferența dintre cele două arhitecturi, deci felul în
care sunt construite etichetele contează mai mult decât alegerea modelului.

**Analiza erorilor.** Curbele ROC (figura `roc_curves.png`, pentru cea mai bună
configurație) arată o ierarhie clară a claselor: bolile cu semne vizuale evidente sunt
detectate foarte bine — Miopie (AUC 0,99), Cataractă (0,98), AMD (0,93) — urmate de
Glaucom (0,85), Normal și Diabet (0,79 fiecare), în timp ce clasele rare și difuze au
cele mai mici valori: Altele (0,71) și Hipertensiune (0,70). Matricele de confuzie
(figura `confusion_per_class.png`) confirmă problema pe clasele rare: la Hipertensiune
modelul a detectat corect doar 1 din 27 de cazuri pozitive (recall foarte mic), iar la
Altele 35 din 104. În schimb, la Cataractă (37 din 45) și Miopie (34 din 39) recall-ul
este ridicat. Tendința este în linie cu literatura (Karthikayan raportează recall ~0,2
pe „Altele”). Harta Grad-CAM (figura `gradcam_example.png`) arată că modelul se
concentrează pe regiuni relevante medical — discul optic și vasele — ceea ce sugerează
că decizia nu se bazează pe artefacte de imagine.

### 4.3 Figuri
- `class_balance.png` — distribuția claselor (pe pacient vs. pe ochi)
- `roc_curves.png` — curbe ROC per clasă
- `confusion_per_class.png` — matrice de confuzie per clasă
- `gradcam_example.png` — Grad-CAM: regiunile pe care se bazează modelul

---

## 5. Concluzii

**Răspunsul la întrebarea de cercetare.** Cea mai bună combinație este ResNet50 cu
fine-tuning complet (scor ODIR 0,577 pe pacient; **0,660 pe ochi**, macro-F1 0,596).
Două concluzii: (1) strategia contează mai mult decât arhitectura — fine-tuning-ul bate
net backbone-ul înghețat, iar ResNet50 și MobileNetV2 sunt aproape echivalente; (2) cel
mai mare câștig vine din **etichetarea pe ochi**, care ridică scorul ODIR cu ~0,08 față
de eticheta oficială pe pacient.

**Ce confirmă ipotezele din SOTA.** (1) Transferul ajută, mai ales adaptarea completă —
în acord cu Raghu et al. (2) Modelele mici sunt competitive — MobileNetV2 ≈ ResNet50.
(3) Dezechilibrul rămâne problema grea: clasele rare au recall slab chiar și cu pierdere
ponderată, în acord cu Li et al. și Karthikayan.

**Contribuția proprie.** Am aplicat un protocol comun (split pe pacient, 3 seed-uri cu
deviație raportată) și am comparat două etichetări. Rezultatele arată, pe toate cele
patru combinații arhitectură × strategie, că etichetarea pe ochi, reconstruită din
diagnosticul fiecărui ochi, este mai curată și mai ușor de învățat decât eticheta
oficială pe pacient.

**Limite.** Lucrăm cu subsetul public (~6400 imagini), mic și puternic dezechilibrat;
etichetarea pe ochi este reconstruită din text și poate conține erori acolo unde
diagnosticul e ambiguu; cele 15 epoci fără early stopping duc la un oarecare
overfitting la fine-tuning (loss de antrenare foarte mic, dar AUC de test moderat);
nu am făcut validare clinică; iar sistemul nu este un triaj propriu-zis, pentru că nu
estimează severitatea.

**Direcții viitoare.** Compararea oversampling vs. pierdere ponderată (Bhati și
Chłopowiec arată că oversampling-ul ajută); early stopping și regularizare împotriva
overfitting-ului; folosirea unui model fundație precum RETFound (fezabil de fine-tunat
chiar pe un GPU T4); și adăugarea unui scor de severitate pentru un triaj real.

---

## 6. Reproductibilitate

Codul complet este disponibil pe GitHub: `https://github.com/ywllya/odir-multilabel`.
Repository-ul conține notebook-ul Colab (`notebooks/colab_run.ipynb`), lista de
dependențe (`requirements.txt`) și documentația (`docs/`). Pentru a reproduce
rezultatele: se deschide notebook-ul în Google Colab (runtime GPU T4), se adaugă un
token Kaggle, apoi se rulează celulele în ordine. Datasetul se descarcă automat de pe
Kaggle; nu este inclus în repository (vezi `.gitignore`). Toate rulările folosesc
seed-uri fixe (42, 1, 2), astfel încât rezultatele să poată fi refăcute identic.
