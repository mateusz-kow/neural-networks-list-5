import time
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torch.utils.data import TensorDataset
import os

os.makedirs("plots", exist_ok=True)


if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


def get_cifar10_loaders(batch_size: int = 128, val_size: int = 5000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_train = datasets.CIFAR10(root="./data", train=True, download=True)
    raw_test = datasets.CIFAR10(root="./data", train=False, download=True)

    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616], device=device).view(1, 3, 1, 1)

    X_full = (
        torch.tensor(raw_train.data, dtype=torch.float32, device=device)
        .permute(0, 3, 1, 2)
        .div_(255.0)
    )
    X_full = (X_full - mean) / std
    y_full = torch.tensor(raw_train.targets, dtype=torch.long, device=device)

    X_test = (
        torch.tensor(raw_test.data, dtype=torch.float32, device=device)
        .permute(0, 3, 1, 2)
        .div_(255.0)
    )
    X_test = (X_test - mean) / std
    y_test = torch.tensor(raw_test.targets, dtype=torch.long, device=device)

    generator = torch.Generator().manual_seed(42)
    indices = torch.randperm(len(X_full), generator=generator)
    val_idx, train_idx = indices[:val_size], indices[val_size:]

    train_dataset = TensorDataset(X_full[train_idx], y_full[train_idx])
    val_dataset = TensorDataset(X_full[val_idx], y_full[val_idx])
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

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
        padding = kernel_size // 2

        for out_ch in channels:
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=not use_batchnorm))
            if use_batchnorm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_ch = out_ch

        self.features = nn.Sequential(*layers)
        self.flatten = nn.Flatten()

        classifier_layers = [
            nn.LazyLinear(fc_hidden),
            nn.ReLU(inplace=True),
        ]
        if dropout_p > 0.0:
            classifier_layers.append(nn.Dropout(p=dropout_p))
        classifier_layers.append(nn.Linear(fc_hidden, num_classes))

        self.classifier = nn.Sequential(*classifier_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.flatten(x)
        return self.classifier(x)


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float, float]:
    model.eval()
    loss_sum = 0.0
    total = 0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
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

    # Inicjalizacja LazyLinear przed kopiowaniem wag i utworzeniem optymalizatora
    sample_x, _ = next(iter(train_loader))
    with torch.no_grad():
        model(sample_x.to(device))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    print(f"\n--- Eksperyment: {name} | Urządzenie: {device} ---")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for X_batch, y_batch in train_loader:
            # 4. Asynchroniczny transfer na GPU
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)  # minimalnie szybsze niż zerowanie zerami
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
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"Epoka {epoch:02d}/{epochs:02d} ({time.time() - t0:.2f}s) | "
                f"Train Loss: {train_loss:.4f} (Acc: {train_acc:.4f}) | "
                f"Val Loss: {val_loss:.4f} (Acc: {val_acc:.4f}, F1: {val_f1:.4f})"
            )

    model.load_state_dict(best_weights)
    return history, model


def plot_histories(histories: dict, title: str, save_path: str | None = None):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    for name, hist in histories.items():
        epochs = range(1, len(hist["val_acc"]) + 1)

        # Walidacja: linia ciągła (zapisujemy obiekt linii, aby pobrać jej kolor)
        (line_acc,) = axes[0].plot(
            epochs,
            hist["val_acc"],
            linestyle="-",
            linewidth=2,
            label=f"{name} [Val] (max: {max(hist['val_acc']):.3f})",
        )
        # Trening: ten sam kolor, linia przerywana
        axes[0].plot(
            epochs,
            hist["train_acc"],
            color=line_acc.get_color(),
            linestyle="--",
            linewidth=1.5,
            alpha=0.8,
            label=f"{name} [Train]",
        )

        # Analogicznie dla Loss
        (line_loss,) = axes[1].plot(
            epochs,
            hist["val_loss"],
            linestyle="-",
            linewidth=2,
            label=f"{name} [Val] (min: {min(hist['val_loss']):.3f})",
        )
        axes[1].plot(
            epochs,
            hist["train_loss"],
            color=line_loss.get_color(),
            linestyle="--",
            linewidth=1.5,
            alpha=0.8,
            label=f"{name} [Train]",
        )

    axes[0].set_title(f"{title} - Accuracy (ciągła: Val, przerywana: Train)")
    axes[0].set_xlabel("Epoka")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title(f"{title} - Loss (ciągła: Val, przerywana: Train)")
    axes[1].set_xlabel("Epoka")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Aktywne urządzenie: {device}")
    if device.type == "cuda":
        print(f"Model GPU: {torch.cuda.get_device_name(0)}")

    train_loader, val_loader, test_loader = get_cifar10_loaders(batch_size=128)

    # =========================================================================
    # CZĘŚĆ 1A: Badanie architektury
    # =========================================================================
    arch_factories = {
        "1. Mała CNN (2 warstwy: 16->32, k=3)": lambda: ConfigurableCNN(channels=[16, 32], kernel_size=3),
        "2. Głębsza CNN (3 warstwy: 32->64->128, k=3)": lambda: ConfigurableCNN(channels=[32, 64, 128], kernel_size=3),
        "3. Szeroka CNN (3 warstwy: 64->128->256, k=3)": lambda: ConfigurableCNN(channels=[64, 128, 256], kernel_size=3),
        "4. Większy filtr (3 warstwy: 32->64->128, k=5)": lambda: ConfigurableCNN(channels=[32, 64, 128], kernel_size=5),
    }

    arch_histories = {}
    for name, build_net in arch_factories.items():
        torch.manual_seed(42)
        torch.cuda.manual_seed(42)
        net = build_net()
        hist, _ = train_cnn_experiment(name, net, train_loader, val_loader, epochs=25, lr=1e-3, weight_decay=0.0)
        arch_histories[name] = hist

    plot_histories(arch_histories, "Część 1A: Architektura", save_path="plots/1a.png")

    # =========================================================================
    # CZĘŚĆ 1B: Techniki regularyzacji
    # =========================================================================
    reg_factories = {
        "Baza (Overfit: 64->128->256)": (
            lambda: ConfigurableCNN(channels=[64, 128, 256], kernel_size=3, use_batchnorm=False, dropout_p=0.0),
            0.0,
        ),
        "+ Dropout (0.5)": (
            lambda: ConfigurableCNN(channels=[64, 128, 256], kernel_size=3, use_batchnorm=False, dropout_p=0.5),
            0.0,
        ),
        "+ AdamW (weight_decay=1e-2)": (
            lambda: ConfigurableCNN(channels=[64, 128, 256], kernel_size=3, use_batchnorm=False, dropout_p=0.0),
            1e-2,
        ),
        "+ BatchNorm2d": (
            lambda: ConfigurableCNN(channels=[64, 128, 256], kernel_size=3, use_batchnorm=True, dropout_p=0.0),
            0.0,
        ),
        "Wszystko razem (BN + Dropout 0.4 + AdamW)": (
            lambda: ConfigurableCNN(channels=[64, 128, 256], kernel_size=3, use_batchnorm=True, dropout_p=0.4),
            1e-2,
        ),
    }

    reg_histories = {}
    best_overall_model = None
    best_overall_name = ""
    best_overall_val = 0.0

    for name, (build_net, wd) in reg_factories.items():
        torch.manual_seed(42)
        torch.cuda.manual_seed(42)
        net = build_net()
        hist, trained_net = train_cnn_experiment(
            name, net, train_loader, val_loader, epochs=25, lr=1e-3, weight_decay=wd
        )
        reg_histories[name] = hist
        max_val = max(hist["val_acc"])
        if max_val > best_overall_val:
            best_overall_val = max_val
            best_overall_model = trained_net
            best_overall_name = name

    plot_histories(reg_histories, "Część 1B: Regularyzacja", save_path="plots/1b.png")

    # =========================================================================
    # Ocena najlepszego modelu na zbiorze testowym
    # =========================================================================
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    test_loss, test_acc, test_f1 = evaluate(best_overall_model, test_loader, nn.CrossEntropyLoss(), device)
    print(
        f"\n>>> WYNIK NA ZBIORZE TESTOWYM [{best_overall_name} | Val Acc={best_overall_val:.4f}]: "
        f"Loss={test_loss:.4f}, Acc={test_acc:.4f}, F1={test_f1:.4f}"
    )
    torch.save(best_overall_model.state_dict(), "best_cnn.pth")
    print("Zapisano najlepszy model")


if __name__ == "__main__":
    main()
