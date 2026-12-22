# Detecție multi-label de boli oculare pe ODIR-5K

Clasificare multi-label a imaginilor de fund de ochi în 8 categorii
(Normal, Diabet, Glaucom, Cataractă, AMD, Hipertensiune, Miopie, Altele),
ca sistem de **pre-screening** care semnalează medicului cazurile suspecte.

## Întrebarea de cercetare

Ce strategie de antrenare (backbone înghețat vs. fine-tuning complet, opțional
de la zero) și ce arhitectură (ResNet50 vs. MobileNetV2) dau cel mai bun
**macro-F1** și **balanced accuracy** pe ODIR-5K, cu clase dezechilibrate și
calcul limitat (Colab gratuit)?

## Ce aduce în plus față de literatură

- **Split pe pacient**: cei doi ochi ai aceluiași pacient nu ajung niciodată
  și în train, și în test (altfel rezultatele sunt umflate).
- **Protocol comun**: aceeași împărțire, aceleași metrici, 3 seed-uri, pentru
  toate combinațiile de arhitectură × strategie.
- Metrici raportate: macro-F1, balanced accuracy, AUC, kappa + scorul final
  ODIR (media kappa/F1/AUC), ca să fie comparabil cu Li et al. (2021).

## Structura proiectului

```
odir-multilabel/
├── README.md
├── requirements.txt
├── src/
│   ├── config.py        # toate setările într-un singur loc
│   ├── data.py          # încărcare CSV + split pe pacient + Dataset
│   ├── model.py         # ResNet50 / MobileNetV2 + strategii de antrenare
│   ├── metrics.py       # macro-F1, balanced acc, AUC, kappa, scor ODIR
│   └── train.py         # bucla de antrenare + evaluare
└── notebooks/
    └── colab_run.ipynb  # notebook de rulat pe Google Colab (GPU gratuit)
```

## Cum se rulează

Recomandat: Google Colab (GPU T4 gratuit). Vezi `notebooks/colab_run.ipynb`.
Instrucțiuni detaliate în notebook.
