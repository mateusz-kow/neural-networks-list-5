# SIECI NEURONOWE – ćwiczenie

Klasyfikacja obrazów CIFAR-10 z wykorzystaniem sieci konwolucyjnych (CNN) i technik regularyzacji

Repozytorium: [https://github.com/mateusz-kow/neural-networks-list-5](https://github.com/mateusz-kow/neural-networks-list-5)

Autor: Mateusz Kowalski 280543

---

### Implementacja

mateusz@mateusz-Aspire-AL16-54P:~/projects/neural-networks-list-5$ uv run main

--- Eksperyment: 1. Mała CNN (2 warstwy: 16->32, k=3) | Urządzenie: cpu ---
Epoka 01/25 (15.6s) | Train Loss: 1.4654 (Acc: 0.4734) | Val Loss: 1.2619 (Acc: 0.5540, F1: 0.5553)
Epoka 05/25 (12.8s) | Train Loss: 0.7556 (Acc: 0.7368) | Val Loss: 0.9353 (Acc: 0.6786, F1: 0.6770)
Epoka 10/25 (14.2s) | Train Loss: 0.3528 (Acc: 0.8794) | Val Loss: 1.0484 (Acc: 0.6936, F1: 0.6960)
Epoka 15/25 (12.3s) | Train Loss: 0.0984 (Acc: 0.9687) | Val Loss: 1.5408 (Acc: 0.6816, F1: 0.6777)
Epoka 20/25 (11.8s) | Train Loss: 0.0614 (Acc: 0.9798) | Val Loss: 2.1038 (Acc: 0.6818, F1: 0.6784)
Epoka 25/25 (10.8s) | Train Loss: 0.0425 (Acc: 0.9856) | Val Loss: 2.4158 (Acc: 0.6758, F1: 0.6753)

--- Eksperyment: 2. Głębsza CNN (3 warstwy: 32->64->128, k=3) | Urządzenie: cpu ---
Epoka 01/25 (22.7s) | Train Loss: 1.4333 (Acc: 0.4786) | Val Loss: 1.1492 (Acc: 0.5906, F1: 0.5778)
Epoka 05/25 (28.7s) | Train Loss: 0.6063 (Acc: 0.7902) | Val Loss: 0.7749 (Acc: 0.7242, F1: 0.7236)
Epoka 10/25 (27.0s) | Train Loss: 0.2110 (Acc: 0.9259) | Val Loss: 0.9272 (Acc: 0.7436, F1: 0.7430)
Epoka 15/25 (26.6s) | Train Loss: 0.0850 (Acc: 0.9712) | Val Loss: 1.4082 (Acc: 0.7338, F1: 0.7345)
Epoka 20/25 (26.7s) | Train Loss: 0.0644 (Acc: 0.9778) | Val Loss: 1.7545 (Acc: 0.7468, F1: 0.7441)
Epoka 25/25 (26.3s) | Train Loss: 0.0517 (Acc: 0.9821) | Val Loss: 2.0743 (Acc: 0.7264, F1: 0.7268)

--- Eksperyment: 3. Szeroka CNN (3 warstwy: 64->128->256, k=3) | Urządzenie: cpu ---
Epoka 01/25 (63.8s) | Train Loss: 1.3738 (Acc: 0.5024) | Val Loss: 1.0953 (Acc: 0.6060, F1: 0.5884)
Epoka 05/25 (71.0s) | Train Loss: 0.4365 (Acc: 0.8448) | Val Loss: 0.7018 (Acc: 0.7688, F1: 0.7677)
Epoka 10/25 (68.6s) | Train Loss: 0.0962 (Acc: 0.9661) | Val Loss: 1.0014 (Acc: 0.7742, F1: 0.7743)
Epoka 15/25 (71.9s) | Train Loss: 0.0607 (Acc: 0.9788) | Val Loss: 1.4517 (Acc: 0.7618, F1: 0.7613)
Epoka 20/25 (71.6s) | Train Loss: 0.0304 (Acc: 0.9900) | Val Loss: 1.6469 (Acc: 0.7690, F1: 0.7684)
Epoka 25/25 (74.8s) | Train Loss: 0.0538 (Acc: 0.9826) | Val Loss: 1.6981 (Acc: 0.7660, F1: 0.7622)

--- Eksperyment: 4. Większy filtr (3 warstwy: 32->64->128, k=5) | Urządzenie: cpu ---
Epoka 01/25 (37.1s) | Train Loss: 1.4274 (Acc: 0.4825) | Val Loss: 1.1146 (Acc: 0.6022, F1: 0.5966)
Epoka 05/25 (38.2s) | Train Loss: 0.5018 (Acc: 0.8229) | Val Loss: 0.7439 (Acc: 0.7412, F1: 0.7394)
Epoka 10/25 (36.7s) | Train Loss: 0.1266 (Acc: 0.9559) | Val Loss: 1.0727 (Acc: 0.7436, F1: 0.7433)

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
