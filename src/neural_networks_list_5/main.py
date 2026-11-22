import copy
import time
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def get_cifar10_loaders(batch_size: int = 128, val_size: int = 5000):
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )

    full_train = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

    generator = torch.Generator().manual_seed(42)
    train_size = len(full_train) - val_size
    train_dataset, val_dataset = random_split(full_train, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader


class ConfigurableCNN(nn.Module):
    def __init__(
        self,
        channels: list[int],
        kernel_size: int = 3,
        use_batchnorm: bool = False,
        dropout_p: float = 0.0,
        fc_hidden: int = 256,
        num_classes: int = 10,
    ):
        super().__init__()
        layers = []
        in_ch = 3
        padding = kernel_size // 2  # Zachowuje rozmiar przed poolingiem

        for out_ch in channels:
            # Gdy używamy BatchNorm, bias w Conv2d jest zbędny
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=not use_batchnorm))
            if use_batchnorm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU())
            # MaxPool2d (2x2) redukuje wymiarowość przestrzenną o połowę (32 -> 16 -> 8 -> 4)
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_ch = out_ch

        self.features = nn.Sequential(*layers)
        self.flatten = nn.Flatten()

        # LazyLinear automatycznie obliczy rozmiar wejścia po spłaszczeniu
        classifier_layers = [
            nn.LazyLinear(fc_hidden),
            nn.ReLU(),
        ]
        if dropout_p > 0.0:
            # Dropout przed ostatnią warstwą liniową (zgodnie z treścią zadania)
            classifier_layers.append(nn.Dropout(p=dropout_p))
        classifier_layers.append(nn.Linear(fc_hidden, num_classes))

        self.classifier = nn.Sequential(*classifier_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.flatten(x)
        return self.classifier(x)


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float, float]:
    model.eval()  # Tryb ewaluacji: wyłącza Dropout, używa ruchomych statystyk w BatchNorm
    loss_sum = 0.0
    total = 0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)

            loss_sum += loss.item() * X_batch.size(0)
            total += X_batch.size(0)
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_targets.extend(y_batch.cpu().tolist())

    avg_loss = loss_sum / total
    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average="macro")
    return avg_loss, acc, f1


def train_cnn_experiment(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 25,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
) -> tuple[dict, nn.Module]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Dummy forward pass, aby zainicjalizować LazyLinear przed podpięciem optimizera
    sample_x, _ = next(iter(train_loader))
    with torch.no_grad():
        model(sample_x.to(device))

    criterion = nn.CrossEntropyLoss()
    # AdamW z weight_decay=0.0 zachowuje się jak standardowy Adam
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    print(f"\n--- Eksperyment: {name} | Urządzenie: {device} ---")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()  # Tryb treningu: włącza Dropout, aktualizuje statystyki BatchNorm
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * X_batch.size(0)
            correct_train += (logits.argmax(dim=1) == y_batch).sum().item()
            total_train += X_batch.size(0)

        train_loss = running_loss / total_train
        train_acc = correct_train / total_train

        val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion, device)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"Epoka {epoch:02d}/{epochs:02d} ({time.time() - t0:.1f}s) | "
                f"Train Loss: {train_loss:.4f} (Acc: {train_acc:.4f}) | "
                f"Val Loss: {val_loss:.4f} (Acc: {val_acc:.4f}, F1: {val_f1:.4f})"
            )

    model.load_state_dict(best_weights)
    return history, model

def main():
    train_loader, val_loader, test_loader = get_cifar10_loaders(batch_size=128)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # =========================================================================
    # CZĘŚĆ 1A: Badanie architektury (liczba warstw, kanałów, rozmiar filtra)
    # Cel: Przebić baseline (~55%) i wywołać wyraźny overfitting (brak regularyzacji)
    # =========================================================================
    arch_configs = {
        "1. Mała CNN (2 warstwy: 16->32, k=3)": ConfigurableCNN(channels=[16, 32], kernel_size=3),
        "2. Głębsza CNN (3 warstwy: 32->64->128, k=3)": ConfigurableCNN(channels=[32, 64, 128], kernel_size=3),
        "3. Szeroka CNN (3 warstwy: 64->128->256, k=3)": ConfigurableCNN(channels=[64, 128, 256], kernel_size=3),
        "4. Większy filtr (3 warstwy: 32->64->128, k=5)": ConfigurableCNN(channels=[32, 64, 128], kernel_size=5),
    }

    arch_histories = {}
    for name, net in arch_configs.items():
        hist, _ = train_cnn_experiment(name, net, train_loader, val_loader, epochs=25, lr=1e-3, weight_decay=0.0)
        arch_histories[name] = hist

    # =========================================================================
    # CZĘŚĆ 1B: Techniki regularyzacji na przeuczonej architekturze [64, 128, 256]
    # =========================================================================
    reg_configs = {
        "Baza (Overfit: 64->128->256)": (
            ConfigurableCNN(channels=[64, 128, 256], kernel_size=3, use_batchnorm=False, dropout_p=0.0),
            0.0,
        ),
        "+ Dropout (0.5)": (
            ConfigurableCNN(channels=[64, 128, 256], kernel_size=3, use_batchnorm=False, dropout_p=0.5),
            0.0,
        ),
        "+ AdamW (weight_decay=1e-2)": (
            ConfigurableCNN(channels=[64, 128, 256], kernel_size=3, use_batchnorm=False, dropout_p=0.0),
            1e-2,
        ),
        "+ BatchNorm2d": (
            ConfigurableCNN(channels=[64, 128, 256], kernel_size=3, use_batchnorm=True, dropout_p=0.0),
            0.0,
        ),
        "Wszystko razem (BN + Dropout 0.4 + AdamW)": (
            ConfigurableCNN(channels=[64, 128, 256], kernel_size=3, use_batchnorm=True, dropout_p=0.4),
            1e-2,
        ),
    }

    reg_histories = {}
    best_overall_model = None
    best_overall_val = 0.0

    for name, (net, wd) in reg_configs.items():
        hist, trained_net = train_cnn_experiment(
            name, net, train_loader, val_loader, epochs=25, lr=1e-3, weight_decay=wd
        )
        reg_histories[name] = hist
        max_val = max(hist["val_acc"])
        if max_val > best_overall_val:
            best_overall_val = max_val
            best_overall_model = trained_net

    # Finalna ocena najlepszego modelu na zbiorze testowym
    test_loss, test_acc, test_f1 = evaluate(best_overall_model, test_loader, nn.CrossEntropyLoss(), device)
    print(f"\n>>> WYNIK NA ZBIORZE TESTOWYM (Najlepsza CNN): Loss={test_loss:.4f}, Acc={test_acc:.4f}, F1={test_f1:.4f}")
