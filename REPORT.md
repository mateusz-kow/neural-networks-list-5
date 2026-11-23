# SIECI NEURONOWE – ćwiczenie

Klasyfikacja obrazów CIFAR-10 z wykorzystaniem sieci konwolucyjnych (CNN) i technik regularyzacji

Repozytorium: [https://github.com/mateusz-kow/neural-networks-list-5](https://github.com/mateusz-kow/neural-networks-list-5)

Autor: Mateusz Kowalski 280543

---

### Implementacja

#### 1A

![](plots/1a.png)

--- Eksperyment: 1. Mała CNN (2 warstwy: 16->32, k=3) | Urządzenie: cuda ---
Epoka 01/25 (1.29s) | Train Loss: 1.4484 (Acc: 0.4795) | Val Loss: 1.2046 (Acc: 0.5720, F1: 0.5604)
Epoka 05/25 (1.19s) | Train Loss: 0.7448 (Acc: 0.7366) | Val Loss: 0.8675 (Acc: 0.6940, F1: 0.6918)
Epoka 10/25 (1.45s) | Train Loss: 0.3360 (Acc: 0.8848) | Val Loss: 0.9706 (Acc: 0.7096, F1: 0.7081)
Epoka 15/25 (1.24s) | Train Loss: 0.0981 (Acc: 0.9696) | Val Loss: 1.4301 (Acc: 0.7134, F1: 0.7132)
Epoka 20/25 (1.32s) | Train Loss: 0.0520 (Acc: 0.9836) | Val Loss: 1.8399 (Acc: 0.7054, F1: 0.7020)
Epoka 25/25 (1.18s) | Train Loss: 0.0358 (Acc: 0.9884) | Val Loss: 2.2340 (Acc: 0.7034, F1: 0.6983)

--- Eksperyment: 2. Głębsza CNN (3 warstwy: 32->64->128, k=3) | Urządzenie: cuda ---
Epoka 01/25 (2.01s) | Train Loss: 1.4425 (Acc: 0.4737) | Val Loss: 1.1587 (Acc: 0.5914, F1: 0.5828)
Epoka 05/25 (2.00s) | Train Loss: 0.5917 (Acc: 0.7925) | Val Loss: 0.7287 (Acc: 0.7510, F1: 0.7516)
Epoka 10/25 (2.00s) | Train Loss: 0.2015 (Acc: 0.9294) | Val Loss: 0.8862 (Acc: 0.7616, F1: 0.7585)
Epoka 15/25 (2.21s) | Train Loss: 0.0825 (Acc: 0.9709) | Val Loss: 1.4066 (Acc: 0.7366, F1: 0.7337)
Epoka 20/25 (2.06s) | Train Loss: 0.0580 (Acc: 0.9796) | Val Loss: 1.5900 (Acc: 0.7590, F1: 0.7568)
Epoka 25/25 (2.01s) | Train Loss: 0.0558 (Acc: 0.9810) | Val Loss: 1.7444 (Acc: 0.7534, F1: 0.7520)

--- Eksperyment: 3. Szeroka CNN (3 warstwy: 64->128->256, k=3) | Urządzenie: cuda ---
Epoka 01/25 (3.83s) | Train Loss: 1.3576 (Acc: 0.5097) | Val Loss: 1.0259 (Acc: 0.6450, F1: 0.6376)
Epoka 05/25 (3.83s) | Train Loss: 0.4318 (Acc: 0.8508) | Val Loss: 0.7263 (Acc: 0.7686, F1: 0.7678)
Epoka 10/25 (3.73s) | Train Loss: 0.1003 (Acc: 0.9649) | Val Loss: 1.0382 (Acc: 0.7696, F1: 0.7677)
Epoka 15/25 (3.77s) | Train Loss: 0.0552 (Acc: 0.9806) | Val Loss: 1.5053 (Acc: 0.7636, F1: 0.7632)
Epoka 20/25 (3.71s) | Train Loss: 0.0545 (Acc: 0.9812) | Val Loss: 1.5203 (Acc: 0.7692, F1: 0.7658)
Epoka 25/25 (3.79s) | Train Loss: 0.0554 (Acc: 0.9819) | Val Loss: 1.8094 (Acc: 0.7576, F1: 0.7555)

--- Eksperyment: 4. Większy filtr (3 warstwy: 32->64->128, k=5) | Urządzenie: cuda ---
Epoka 01/25 (3.39s) | Train Loss: 1.4535 (Acc: 0.4728) | Val Loss: 1.1839 (Acc: 0.5822, F1: 0.5745)
Epoka 05/25 (3.40s) | Train Loss: 0.5161 (Acc: 0.8188) | Val Loss: 0.7790 (Acc: 0.7414, F1: 0.7417)
Epoka 10/25 (3.46s) | Train Loss: 0.1345 (Acc: 0.9520) | Val Loss: 1.1915 (Acc: 0.7466, F1: 0.7459)
Epoka 15/25 (3.36s) | Train Loss: 0.0837 (Acc: 0.9718) | Val Loss: 1.4695 (Acc: 0.7472, F1: 0.7450)
Epoka 20/25 (3.37s) | Train Loss: 0.0761 (Acc: 0.9743) | Val Loss: 1.7661 (Acc: 0.7358, F1: 0.7347)
Epoka 25/25 (3.51s) | Train Loss: 0.0610 (Acc: 0.9806) | Val Loss: 1.9251 (Acc: 0.7412, F1: 0.7408)

#### 1B

![](plots/1b.png)

--- Eksperyment: Baza (Overfit: 64->128->256) | Urządzenie: cuda ---
Epoka 01/25 (3.73s) | Train Loss: 1.3804 (Acc: 0.5013) | Val Loss: 1.0991 (Acc: 0.6178, F1: 0.6070)
Epoka 05/25 (3.73s) | Train Loss: 0.4635 (Acc: 0.8373) | Val Loss: 0.6950 (Acc: 0.7642, F1: 0.7607)
Epoka 10/25 (3.82s) | Train Loss: 0.1120 (Acc: 0.9601) | Val Loss: 1.0419 (Acc: 0.7656, F1: 0.7617)
Epoka 15/25 (3.73s) | Train Loss: 0.0614 (Acc: 0.9788) | Val Loss: 1.5191 (Acc: 0.7588, F1: 0.7570)
Epoka 20/25 (3.83s) | Train Loss: 0.0501 (Acc: 0.9831) | Val Loss: 1.6656 (Acc: 0.7634, F1: 0.7623)
Epoka 25/25 (3.71s) | Train Loss: 0.0353 (Acc: 0.9876) | Val Loss: 1.9539 (Acc: 0.7576, F1: 0.7563)

--- Eksperyment: + Dropout (0.5) | Urządzenie: cuda ---
Epoka 01/25 (3.75s) | Train Loss: 1.4951 (Acc: 0.4560) | Val Loss: 1.1326 (Acc: 0.5990, F1: 0.5947)
Epoka 05/25 (3.85s) | Train Loss: 0.6579 (Acc: 0.7724) | Val Loss: 0.6836 (Acc: 0.7654, F1: 0.7634)
Epoka 10/25 (3.72s) | Train Loss: 0.3317 (Acc: 0.8806) | Val Loss: 0.7448 (Acc: 0.7744, F1: 0.7721)
Epoka 15/25 (3.84s) | Train Loss: 0.1931 (Acc: 0.9289) | Val Loss: 0.9062 (Acc: 0.7764, F1: 0.7754)
Epoka 20/25 (3.72s) | Train Loss: 0.1447 (Acc: 0.9479) | Val Loss: 1.0340 (Acc: 0.7838, F1: 0.7832)
Epoka 25/25 (3.82s) | Train Loss: 0.1138 (Acc: 0.9599) | Val Loss: 1.1744 (Acc: 0.7858, F1: 0.7864)

--- Eksperyment: + AdamW (weight_decay=1e-2) | Urządzenie: cuda ---
Epoka 01/25 (3.77s) | Train Loss: 1.3564 (Acc: 0.5107) | Val Loss: 1.0083 (Acc: 0.6438, F1: 0.6341)
Epoka 05/25 (3.74s) | Train Loss: 0.4152 (Acc: 0.8555) | Val Loss: 0.6960 (Acc: 0.7656, F1: 0.7660)
Epoka 10/25 (3.84s) | Train Loss: 0.0827 (Acc: 0.9710) | Val Loss: 1.0730 (Acc: 0.7772, F1: 0.7753)
Epoka 15/25 (3.73s) | Train Loss: 0.0652 (Acc: 0.9785) | Val Loss: 1.2591 (Acc: 0.7738, F1: 0.7723)
Epoka 20/25 (3.84s) | Train Loss: 0.0570 (Acc: 0.9804) | Val Loss: 1.3408 (Acc: 0.7680, F1: 0.7686)
Epoka 25/25 (3.73s) | Train Loss: 0.0370 (Acc: 0.9874) | Val Loss: 1.6895 (Acc: 0.7676, F1: 0.7664)

--- Eksperyment: + BatchNorm2d | Urządzenie: cuda ---
Epoka 01/25 (4.23s) | Train Loss: 1.2770 (Acc: 0.5383) | Val Loss: 1.0531 (Acc: 0.6306, F1: 0.6192)
Epoka 05/25 (4.32s) | Train Loss: 0.4789 (Acc: 0.8319) | Val Loss: 0.6837 (Acc: 0.7734, F1: 0.7719)
Epoka 10/25 (4.26s) | Train Loss: 0.1422 (Acc: 0.9511) | Val Loss: 0.8764 (Acc: 0.7776, F1: 0.7787)
Epoka 15/25 (4.22s) | Train Loss: 0.0858 (Acc: 0.9694) | Val Loss: 0.8209 (Acc: 0.8148, F1: 0.8152)
Epoka 20/25 (4.27s) | Train Loss: 0.0467 (Acc: 0.9840) | Val Loss: 1.1132 (Acc: 0.8068, F1: 0.8041)
Epoka 25/25 (4.28s) | Train Loss: 0.0397 (Acc: 0.9867) | Val Loss: 1.1735 (Acc: 0.7960, F1: 0.7976)

--- Eksperyment: Wszystko razem (BN + Dropout 0.4 + AdamW) | Urządzenie: cuda ---
Epoka 01/25 (4.27s) | Train Loss: 1.4435 (Acc: 0.4758) | Val Loss: 1.1514 (Acc: 0.5974, F1: 0.5973)
Epoka 05/25 (4.24s) | Train Loss: 0.7062 (Acc: 0.7537) | Val Loss: 0.8050 (Acc: 0.7360, F1: 0.7375)
Epoka 10/25 (4.24s) | Train Loss: 0.4193 (Acc: 0.8533) | Val Loss: 0.7124 (Acc: 0.7704, F1: 0.7694)
Epoka 15/25 (4.33s) | Train Loss: 0.2453 (Acc: 0.9127) | Val Loss: 0.6718 (Acc: 0.8068, F1: 0.8063)
Epoka 20/25 (4.23s) | Train Loss: 0.1437 (Acc: 0.9490) | Val Loss: 0.7580 (Acc: 0.8078, F1: 0.8045)
Epoka 25/25 (4.24s) | Train Loss: 0.1087 (Acc: 0.9623) | Val Loss: 0.8701 (Acc: 0.8056, F1: 0.8048)

#### Finalna ocena najlepszego modelu na zbiorze testowym

WYNIK NA ZBIORZE TESTOWYM (Najlepsza CNN): Loss=0.8669, Acc=0.7966, F1=0.7987
Zapisano najepszy model

### Baseline CIFAR-10 (wykonany w ramach listy 4)

![](plots_l4/cifar10_baseline_loss.png)

Epoka 01/15 (13.0s) | Train Loss: 1.6670 | Test Loss: 1.4797 | Test Acc: 0.4746 | Macro F1: 0.4676

Epoka 02/15 (9.3s) | Train Loss: 1.4797 | Test Loss: 1.3684 | Test Acc: 0.5129 | Macro F1: 0.5067

Epoka 03/15 (9.0s) | Train Loss: 1.3948 | Test Loss: 1.3463 | Test Acc: 0.5183 | Macro F1: 0.5123

Epoka 04/15 (9.4s) | Train Loss: 1.3361 | Test Loss: 1.3128 | Test Acc: 0.5314 | Macro F1: 0.5247

Epoka 05/15 (11.3s) | Train Loss: 1.2821 | Test Loss: 1.2796 | Test Acc: 0.5443 | Macro F1: 0.5392

Epoka 06/15 (9.1s) | Train Loss: 1.2364 | Test Loss: 1.2478 | Test Acc: 0.5556 | Macro F1: 0.5517

Epoka 07/15 (8.7s) | Train Loss: 1.1894 | Test Loss: 1.2353 | Test Acc: 0.5580 | Macro F1: 0.5549

Epoka 08/15 (9.3s) | Train Loss: 1.1428 | Test Loss: 1.2227 | Test Acc: 0.5673 | Macro F1: 0.5640

Epoka 09/15 (8.2s) | Train Loss: 1.1020 | Test Loss: 1.2071 | Test Acc: 0.5663 | Macro F1: 0.5633

Epoka 10/15 (8.2s) | Train Loss: 1.0582 | Test Loss: 1.1980 | Test Acc: 0.5736 | Macro F1: 0.5706

Epoka 11/15 (8.4s) | Train Loss: 1.0215 | Test Loss: 1.1851 | Test Acc: 0.5791 | Macro F1: 0.5765

Epoka 12/15 (8.2s) | Train Loss: 0.9841 | Test Loss: 1.1830 | Test Acc: 0.5820 | Macro F1: 0.5792

Epoka 13/15 (8.2s) | Train Loss: 0.9611 | Test Loss: 1.1787 | Test Acc: 0.5814 | Macro F1: 0.5775

Epoka 14/15 (8.1s) | Train Loss: 0.9396 | Test Loss: 1.1758 | Test Acc: 0.5830 | Macro F1: 0.5802

Epoka 15/15 (8.3s) | Train Loss: 0.9330 | Test Loss: 1.1750 | Test Acc: 0.5841 | Macro F1: 0.5821

#### Wnioski

Loss pozostał dość duży pomimo zastosowania 15 epok. Świadczy to o tym, że liczba epok jest za mała, albo model jest zbyt mały. Decyzja o takim rozmiarze modelu została podjęta z uwagi na ograniczony czas oraz ograniczenia sprzętowe.

Rozwizaniem problemu może być użycie google collab w celu wytrenowania większego modelu lub przeprowadzenie treningu na innym sprzęcie.

---

Wykorzystanie generatywnej sztucznej inteligencji w ramach zadania ogranicało się głównie do wygenerowania kodu tworzącego wykresy oraz liczącego metryki a także naprawy błędów wykorzystania biblioteki pytorch.


opisać jako proces jak wygląda eliminowanie różnic implementacyjnych
