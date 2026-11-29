import copy
import os
import time
import matplotlib.pyplot as plt
import numpy as np
import torch
from captum.attr import LayerAttribution, LayerGradCam, NoiseTunnel, Occlusion, Saliency
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
import os

os.makedirs("plots", exist_ok=True)

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transfer_loaders(
    img_size: int = 224,
    batch_size: int = 64,
    train_subset: int = 15000,
    val_subset: int = 3000,
    test_subset: int = 2000,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    tf_list = []
    if img_size != 32:
        tf_list.append(transforms.Resize((img_size, img_size)))
    tf_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    transform = transforms.Compose(tf_list)

    full_train = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    full_test = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

    generator = torch.Generator().manual_seed(42)
    perm_train = torch.randperm(len(full_train), generator=generator).tolist()
    val_indices = perm_train[:val_subset]
    train_indices = perm_train[val_subset : val_subset + train_subset]

    perm_test = torch.randperm(len(full_test), generator=generator).tolist()
    test_indices = perm_test[:test_subset]

    train_ds = Subset(full_train, train_indices)
    val_ds = Subset(full_train, val_indices)
    test_ds = Subset(full_test, test_indices)

    num_workers = 2 if os.name != "nt" else 0
    pin = torch.cuda.is_available()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    return train_loader, val_loader, test_loader


def disable_inplace_relu(module: nn.Module):
    for m in module.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False


def build_pretrained_model(arch: str = "resnet18", num_classes: int = 10) -> tuple[nn.Module, list[nn.Parameter], list[nn.Parameter]]:
    if arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=False),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
        head_params = list(model.fc.parameters())
    elif arch == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        head_params = list(model.classifier[3].parameters())
    else:
        raise ValueError(f"Nieobsługiwana architektura: {arch}")

    disable_inplace_relu(model)
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    return model, backbone_params, head_params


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


def train_transfer_experiment(
    name: str,
    arch: str,
    strategy: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 10,
    unfreeze_epoch: int = 4,
) -> tuple[dict, nn.Module]:
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, backbone_params, head_params = build_pretrained_model(arch=arch)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    scheduler = None

    if strategy == "frozen":
        for p in backbone_params:
            p.requires_grad = False
        optimizer = torch.optim.AdamW(head_params, lr=1e-3, weight_decay=1e-2)

    elif strategy == "two_stage":
        for p in backbone_params:
            p.requires_grad = False
        optimizer = torch.optim.AdamW(head_params, lr=1e-3, weight_decay=1e-2)

    elif strategy == "diff_lr_warmup":
        for p in backbone_params:
            p.requires_grad = True
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": 1e-4},
                {"params": head_params, "lr": 1e-3},
            ],
            weight_decay=1e-2,
        )
        scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=2)
    else:
        raise ValueError(f"Nieznana strategia: {strategy}")

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    print(f"\n--- Eksperyment: {name} | Arch: {arch} | Strategia: {strategy} ---")

    for epoch in range(1, epochs + 1):
        if strategy == "two_stage" and epoch == unfreeze_epoch:
            print(f"  [Epoka {epoch}] Odmrażanie ekstraktora cech i obniżenie LR do 1e-4...")
            for p in backbone_params:
                p.requires_grad = True
            optimizer = torch.optim.AdamW(
                [
                    {"params": backbone_params, "lr": 1e-4},
                    {"params": head_params, "lr": 3e-4},
                ],
                weight_decay=1e-2,
            )

        t0 = time.time()
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * X_batch.size(0)
            correct_train += (logits.argmax(dim=1) == y_batch).sum().item()
            total_train += X_batch.size(0)

        if scheduler is not None:
            scheduler.step()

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

        if epoch % 2 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"Epoka {epoch:02d}/{epochs:02d} ({time.time() - t0:.2f}s) | "
                f"Train Loss: {train_loss:.4f} (Acc: {train_acc:.4f}) | "
                f"Val Loss: {val_loss:.4f} (Acc: {val_acc:.4f}, F1: {val_f1:.4f})"
            )

    model.load_state_dict(best_weights)
    return history, model.to(device)


def plot_histories(histories: dict, title: str, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    for name, hist in histories.items():
        epochs = range(1, len(hist["val_acc"]) + 1)
        (line_acc,) = axes[0].plot(
            epochs, hist["val_acc"], linestyle="-", linewidth=2,
            label=f"{name} [Val] (max: {max(hist['val_acc']):.3f})",
        )
        axes[0].plot(
            epochs, hist["train_acc"], color=line_acc.get_color(), linestyle="--", linewidth=1.5, alpha=0.8,
            label=f"{name} [Train]",
        )

        (line_loss,) = axes[1].plot(
            epochs, hist["val_loss"], linestyle="-", linewidth=2,
            label=f"{name} [Val] (min: {min(hist['val_loss']):.3f})",
        )
        axes[1].plot(
            epochs, hist["train_loss"], color=line_loss.get_color(), linestyle="--", linewidth=1.5, alpha=0.8,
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
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def denormalize(tensor_img: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN, device=tensor_img.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor_img.device).view(3, 1, 1)
    img = (tensor_img * std + mean).clamp(0, 1)
    return img.permute(1, 2, 0).cpu().numpy()


def normalize_map(attr_map: np.ndarray) -> np.ndarray:
    attr_map = np.maximum(attr_map, 0)
    max_val = attr_map.max()
    return attr_map / (max_val + 1e-8)


def explain_predictions_captum(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    save_path: str = "plots/2c_captum.png",
    num_each: int = 3,
):
    model.eval()
    disable_inplace_relu(model)

    correct_samples = []
    wrong_samples = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            preds = model(X_batch).argmax(dim=1).cpu()
            for img, true_y, pred_y in zip(X_batch.cpu(), y_batch, preds):
                if true_y == pred_y and len(correct_samples) < num_each:
                    correct_samples.append((img, true_y.item(), pred_y.item()))
                elif true_y != pred_y and len(wrong_samples) < num_each:
                    wrong_samples.append((img, true_y.item(), pred_y.item()))
            if len(correct_samples) >= num_each and len(wrong_samples) >= num_each:
                break

    samples = correct_samples + wrong_samples

    # 3 różne metody wyjaśniania z Captum:
    # 1. SmoothGrad (NoiseTunnel + Saliency) - redukuje szum czystego gradientu
    saliency_nt = NoiseTunnel(Saliency(model))
    # 2. LayerGradCam na ostatnim bloku konwolucyjnym ResNet18
    gradcam = LayerGradCam(model, model.layer4[-1])
    # 3. Occlusion - okno ~20% (45px dla 224px), krok ~10% (22px)
    occlusion = Occlusion(model)

    fig, axes = plt.subplots(len(samples), 4, figsize=(14, 3.3 * len(samples)))

    for row_idx, (img_tensor, true_y, pred_y) in enumerate(samples):
        inp = img_tensor.unsqueeze(0).to(device).requires_grad_(True)
        rgb = denormalize(img_tensor)

        # 1. SmoothGrad Saliency
        attr_sal = saliency_nt.attribute(inp, nt_type="smoothgrad", nt_samples=10, stdevs=0.15, target=pred_y)
        sal_map = normalize_map(attr_sal.squeeze(0).abs().max(dim=0)[0].detach().cpu().numpy())

        # 2. LayerGradCam
        attr_gc = gradcam.attribute(inp, target=pred_y)
        attr_gc_up = LayerAttribution.interpolate(attr_gc, (224, 224), interpolate_mode="bilinear")
        gc_map = normalize_map(attr_gc_up.squeeze().detach().cpu().numpy())

        # 3. Occlusion
        with torch.no_grad():
            attr_occ = occlusion.attribute(
                inp.detach(),
                strides=(3, 22, 22),
                target=pred_y,
                sliding_window_shapes=(3, 45, 45),
                baselines=0.0,
            )
        occ_map = normalize_map(attr_occ.squeeze(0).mean(dim=0).cpu().numpy())

        status = "POPRAWNA" if true_y == pred_y else "BŁĘDNA"
        axes[row_idx, 0].imshow(rgb)
        axes[row_idx, 0].set_title(
            f"[{status}]\nPrawda: {CIFAR10_CLASSES[true_y]} | Pred: {CIFAR10_CLASSES[pred_y]}",
            fontsize=9,
            color="darkgreen" if true_y == pred_y else "crimson",
        )

        axes[row_idx, 1].imshow(sal_map, cmap="hot")
        axes[row_idx, 1].set_title("SmoothGrad (Saliency)", fontsize=9)

        axes[row_idx, 2].imshow(rgb)
        axes[row_idx, 2].imshow(gc_map, cmap="jet", alpha=0.5)
        axes[row_idx, 2].set_title("LayerGradCam (layer4)", fontsize=9)

        axes[row_idx, 3].imshow(rgb)
        axes[row_idx, 3].imshow(occ_map, cmap="jet", alpha=0.5)
        axes[row_idx, 3].set_title("Occlusion (45x45, stride 22)", fontsize=9)

        for col_idx in range(4):
            axes[row_idx, col_idx].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Aktywne urządzenie: {device}")

    train_224, val_224, test_224 = get_transfer_loaders(img_size=224, batch_size=64)
    train_32, val_32, test_32 = get_transfer_loaders(img_size=32, batch_size=128)

    # =========================================================================
    # CZĘŚĆ 2A: Strategie Transfer Learningu (2 modele, min. 3 konfiguracje)
    # =========================================================================
    tl_configs = [
        ("1. ResNet18 - Frozen backbone", "resnet18", "frozen"),
        ("2. ResNet18 - Two-stage unfreeze", "resnet18", "two_stage"),
        ("3. ResNet18 - Diff LR + Warmup", "resnet18", "diff_lr_warmup"),
        ("4. MobileNetV3 - Diff LR + Warmup", "mobilenet_v3_small", "diff_lr_warmup"),
    ]

    tl_histories = {}
    best_resnet224 = None
    best_resnet_acc = 0.0

    for exp_name, arch, strat in tl_configs:
        hist, trained_model = train_transfer_experiment(
            exp_name, arch, strat, train_224, val_224, epochs=10, unfreeze_epoch=4
        )
        tl_histories[exp_name] = hist
        if arch == "resnet18" and max(hist["val_acc"]) > best_resnet_acc:
            best_resnet_acc = max(hist["val_acc"])
            best_resnet224 = trained_model

    plot_histories(tl_histories, "Część 2A: Strategie Transfer Learningu (224x224)", "plots/2a_strategies.png")

    # =========================================================================
    # CZĘŚĆ 2B: Wpływ rozdzielczości dla ResNet18 (32x32 vs 224x224)
    # =========================================================================
    hist_res32, model_res32 = train_transfer_experiment(
        "ResNet18 (32x32, bez przeskalowania)", "resnet18", "diff_lr_warmup", train_32, val_32, epochs=10
    )
    res_histories = {
        "ResNet18 (32x32 - oryginalny CIFAR10)": hist_res32,
        "ResNet18 (224x224 - przeskalowany)": tl_histories["3. ResNet18 - Diff LR + Warmup"],
    }
    plot_histories(res_histories, "Część 2B: Wpływ rozdzielczości (ResNet18)", "plots/2b_resolution.png")

    # Ewaluacja na zbiorze testowym
    criterion = nn.CrossEntropyLoss()
    l32, a32, f32 = evaluate(model_res32, test_32, criterion, device)
    l224, a224, f224 = evaluate(best_resnet224, test_224, criterion, device)
    print(f"\n>>> TEST ResNet18 (32x32):  Loss={l32:.4f}, Acc={a32:.4f}, F1={f32:.4f}")
    print(f">>> TEST ResNet18 (224x224): Loss={l224:.4f}, Acc={a224:.4f}, F1={f224:.4f}")

    # =========================================================================
    # CZĘŚĆ 2C: Wyjaśnialność modelu z biblioteką Captum
    # =========================================================================
    print("\nGenerowanie map istotności Captum (SmoothGrad, LayerGradCam, Occlusion)...")
    explain_predictions_captum(best_resnet224, test_224, device, save_path="plots/2c_captum.png", num_each=3)


if __name__ == "__main__":
    main()
