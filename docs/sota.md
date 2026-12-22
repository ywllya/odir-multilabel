# Starea artei (SOTA): detecție multi-label de boli oculare pe ODIR-5K

> Document de ~2 pagini. Încadrare: **detecție multi-label** a bolilor oculare din
> imagini de fund de ochi (pre-screening), nu triaj în sens strict. Toate cifrele
> provin din articolele originale (verificate în text); sursele marcate „secundar”
> nu au fost consultate în original.

## 1. Întrebarea și criteriile de selecție

**Întrebarea de cercetare.** Pe ODIR-5K, cu clase dezechilibrate și calcul limitat
(Colab gratuit), ce **strategie de antrenare** (backbone înghețat vs. fine-tuning
complet, opțional de la zero) și ce **arhitectură** (ResNet50 vs. MobileNetV2) dau
cel mai bun macro-F1 și cea mai bună balanced accuracy pentru clasificarea
multi-label a imaginilor de fund de ochi în 8 categorii (N, D, G, C, A, H, M, O)?

**Criterii de includere.** Lucrarea (a) folosește ODIR-5K / imagini de fund de ochi
cu mai multe boli, ori este referință pentru transfer learning în imagistica
medicală; (b) raportează cel puțin F1 sau AUC; (c) descrie metoda suficient pentru
comparație; (d) tratează arhitecturi, strategii de antrenare sau dezechilibrul de
clase. **Excludere:** doar OCT, fără metrici, protocol nedescris. **Perioada:**
2019–2026.

**Căutare.** Expresii pe ODIR-5K (transfer learning, dezechilibru de clase,
fine-tuning vs. from scratch) și pe transfer learning medical. Sursele reținute
sunt listate la Referințe; cele patru lucrări arXiv au fost citite în original.

## 2. Lucrările selectate și comparația

### 2.1 Benchmark-ul de referință al setului — Li et al. (2021)
Lucrarea care a lansat setul (numit oficial **OIA-ODIR**): 10.000 imagini de la
5.000 de pacienți, 8 clase, împărțite 3.500 / 500 / 1.000 pacienți (train / off-site
/ on-site). Intrarea rețelei sunt **ambele imagini** ale pacientului, fuzionate
(sum / product / concat), urmate de 8 clasificatori binari. Evaluează 9 rețele
preantrenate pe ImageNet.
**Rezultat:** cel mai bun scor final (media kappa/F1/AUC) **0,7516** cu Inception-v4
(fuziune product). Observație cheie: **adâncimea mai mare nu ajută** singură;
contează fuziunea trăsăturilor. ResNet-50 iese mai slab (~0,65–0,67).
**Relevanță/limite:** referința setului; arhitecturi mai vechi, date doar din China;
etichetă la nivel de pacient; clasele puternic dezechilibrate (H < 1/10 din N).

### 2.2 Tratarea dezechilibrului cu atenție + resampling — Bhati et al. (2022), DKCNet
Propune **DKCNet** (bloc de atenție cu convoluții dilatate + squeeze-excitation)
peste un backbone (cel mai bun: Inception-ResNet). Tratează ochii **individual** și
derivă eticheta fiecărui ochi din **diagnostic keywords** — aceeași idee pe care o
folosim și noi pentru `y_eye`. Rezolvă dezechilibrul prin oversampling / undersampling.
**Rezultat (cu oversampling):** **AUC 96,08; F1 94,28; kappa 0,81** (InceptionResnet +
DKC). Oversampling > undersampling > fără resampling.
**Limite:** split 80/20 la nivel de imagine (nu pe pacient) — risc de scurgere;
cifrele mari trebuie citite în acest context.

### 2.3 Arhitectură + explicabilitate — Karthikayan et al. (2024)
Compară ResNet **normal vs. dilatat** (ResNet-18…152) pe subsetul public ODIR
(7.000 imagini / 3.500 pacienți; „test ascuns ca parte a competiției”), cu LIME,
RISE, Grad-CAM.
**Rezultat:** acuratețe 0,62–0,79; **F1 mediu 0,54–0,71**; dilatarea ajută mai ales
modelele adânci (ResNet-152: F1 0,58 → 0,70). Recall foarte mic pe „Altele” (~0,2).
**Relevanță:** folosește **exact subsetul public** pe care îl folosim și noi;
confirmă că recunoașterea clasei „Altele” e grea. **Limite:** rulări unice, fără
varianță; multiclass + softmax (nu multi-label cu sigmoid).

### 2.4 Când ajută transferul — Raghu et al. (2019), Transfusion (NeurIPS)
Studiu de referință despre transfer learning medical, pe retină (DR referabilă) și
CheXpert. Compară ResNet50 / Inception-v3 vs. CNN mici, de la zero vs. preantrenat.
**Rezultat:** pe retină, transferul aduce câștig mic cu date multe (ResNet50
96,4 → 96,7 AUC); cu puține date (5.000) câștigul e mai mare (92,2 → 94,6).
Modelele mici ating performanță comparabilă. Split-ul se face **pe pacient**
(„to ensure no accidental similarity”).
**Relevanță:** (1) justifică ipoteza noastră că fine-tuning-ul ajută mai ales cu
date puține; (2) **validează alegerea noastră de split pe pacient** ca standard
medical.

### 2.5 Dezechilibru + bias de date — Chłopowiec et al. (2023), Diagnostics
Fuzionează **22 de seturi publice** într-unul singur (86.415 N, 3.787 GL, 632 AMD,
34.379 DR), păstrând **doar 4 clase** (DR, AMD, Glaucom, Normal). Exclude intenționat
cataracta (argumentează că nu e boală retiniană), miopia și hipertensiunea (fără
utilitate de screening). Backbone-uri: **ConvNeXt-Tiny, RegNetY, ResNet50**; tratarea
dezechilibrului prin pierdere ponderată + învățare în două etape, comparată cu
oversampling (ROS) și undersampling (RUS), cu 10-fold cross-validation.
**Rezultat (ConvNeXt-Tiny):** acuratețe generală **80,46 ± 1,48**; AUC mediu
**95,10 ± 0,36**; F1 **80,93**. **ROS (oversampling) > two-stage > RUS** — confirmă
ipoteza că oversampling-ul ajută. ResNet50 e foarte aproape de ConvNeXt (AUC 95,09).
**Relevanță:** cel mai apropiat de alegerile noastre (ResNet50, pierdere ponderată,
rulări multiple cu deviație). **Limite:** fără clasa „Altele”, fără cataractă/miopie/
hipertensiune (deci nu cele 8 clase ODIR), nevalidat clinic.

### 2.6 Direcție viitoare — RETFound (Zhou et al., Nature 2023)
Model fundație antrenat **self-supervised** (masked autoencoder) pe ~1,6M imagini
retiniene (904k CFP + 736k OCT), apoi adaptat pe sarcini cu etichete.
**Rezultat (diabetic retinopathy, AUROC):** 0,943 (APTOS), 0,822 (IDRID), 0,884
(MESSIDOR-2); întrece transferul clasic din ImageNet, mai ales cu **puține etichete**.
Detaliu relevant pentru noi: **fine-tuning-ul a rulat pe o singură NVIDIA Tesla T4**
(exact GPU-ul din Colab gratuit), ~70 min / 1.000 imagini — deci adaptarea e fezabilă
pe resurse modeste. Nu îl antrenăm (preantrenarea cere 8×A100, 2 săptămâni); îl
menționăm ca direcție.

### Tabel comparativ

| Lucrare | Date / protocol | Metodă | Rezultat (sursă) | Limite |
|---|---|---|---|---|
| Li et al. 2021 | OIA-ODIR 10k/5k, split pe pacient 3500/500/1000 | 9 CNN ImageNet, fuziune 2 ochi | Final 0,7516 (Inception-v4) | arhitecturi vechi; etichetă pe pacient |
| Bhati et al. 2022 | ODIR, 80/20 pe imagine, etichetă pe ochi | DKCNet (atenție+SE) + resampling | AUC 96,08; F1 94,28; κ 0,81 | split nu e pe pacient |
| Karthikayan 2024 | subset public 7k/3,5k | ResNet normal vs dilatat + XAI | F1 0,54–0,71 | rulări unice; multiclass |
| Chłopowiec 2023 | 22 seturi fuzionate, 4 clase, 10-fold | ConvNeXt/RegNet/ResNet50, weighted + 2-stage | acc 80,46; AUC 95,10 (ConvNeXt) | fără clasa „Altele”, fără C/M/H |
| Raghu et al. 2019 | Retină (DR) + CheXpert, split pe pacient | ResNet50/Inc-v3 vs CNN mici | ResNet50 96,4→96,7 AUC | sarcină binară, nu multi-label |
| RETFound 2023 | 1,6M imagini, self-supervised | model fundație (MAE) | DR AUROC 0,82–0,94 | preantrenare costisitoare |

## 3. Sinteza: ce lipsește și ce testăm

Din literatură reținem trei lucruri: (1) transferul din ImageNet ajută **mai mult cu
date puține** (Raghu); (2) dezechilibrul se tratează cel mai bine prin **oversampling**
sau pierdere ponderată (Bhati, Chłopowiec); (3) adâncimea singură nu ajută, contează
structura (Li, Karthikayan). Trei goluri rămân:

- **Comparabilitate.** Protocoalele diferă (split pe imagine vs. pe pacient, metrici
  diferite), deci cifrele din articole nu stau în același clasament.
- **Comparație sistematică a strategiilor de antrenare** pe ODIR-5K, sub **același
  protocol** și cu **mai multe seed-uri** (lipsește în Karthikayan, care are rulări
  unice).
- **Efectul etichetării.** Eticheta oficială pe pacient introduce zgomot pentru un
  model care vede o singură imagine; Bhati derivă etichete pe ochi, dar fără a
  compara explicit cele două variante sub același protocol.

**Ce testăm noi.** Sub un protocol comun (split **pe pacient**, 3 seed-uri, pierdere
ponderată), comparăm:
- **2 arhitecturi**: ResNet50 vs. MobileNetV2;
- **2 strategii**: backbone înghețat vs. fine-tuning complet (opțional de la zero);
- **2 etichetări**: pe pacient (oficial) vs. pe ochi (derivată din diagnostic
  keywords), pentru a cuantifica zgomotul de etichetare.
Metrici: macro-F1, balanced accuracy, AUC, kappa și scorul final ODIR (media
kappa/F1/AUC).

## Referințe
1. Li, Li, Hu, Wang, Kang (2021). *A Benchmark of Ocular Disease Intelligent
   Recognition: One Shot for Multi-disease Detection.* arXiv:2102.07978.
2. Bhati, Gour, Khanna, Ojha (2022). *Discriminative Kernel Convolution Network for
   Multi-Label Ophthalmic Disease Detection on Imbalanced Fundus Image Dataset.*
   arXiv:2207.07918 (Computers in Biology and Medicine, 2023).
3. Karthikayan, Varshan, Kattamuri, Jayaraman (2024). *Explainable AI: Comparative
   Analysis of Normal and Dilated ResNet Models for Fundus Disease Classification.*
   arXiv:2407.05440.
4. Chłopowiec, Karanowski, Skrzypczak, Grzesiuk, Chłopowiec, Tabakov (2023).
   *Counteracting Data Bias and Class Imbalance — Towards a Useful and Reliable Retinal
   Disease Recognition System.* Diagnostics 13(11):1904. MDPI.
5. Raghu, Zhang, Kleinberg, Bengio (2019). *Transfusion: Understanding Transfer
   Learning for Medical Imaging.* NeurIPS 2019. arXiv:1902.07208.
6. Zhou, Chia, Wagner et al. (2023). *A foundation model for generalizable disease
   detection from retinal images (RETFound).* Nature 622:156–163.
   doi:10.1038/s41586-023-06555-x.
