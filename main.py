"""BRISC2025 brain-tumor classification 

Models
------
Classification: torchvision EfficientNet-B1, ImageNet-pretrained.


Expected dataset layout
-----------------------
DATA_ROOT/
  classification_task/
    train/{glioma,meningioma,pituitary,no_tumor}/
    test/{glioma,meningioma,pituitary,no_tumor}/


This is research/educational code, not a clinical diagnostic system.
"""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from torchvision.models import EfficientNet_B1_Weights

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)



# -----------------------------------------------------------------------------
# Configuration defaults. Override most of these from the command line.
# -----------------------------------------------------------------------------
CLASS_SIZE = 224
CLASS_NAMES_EXPECTED = {"glioma", "meningioma", "pituitary", "no_tumor"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic mode improves repeatability, sometimes at a small speed cost.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA GPU not found. Training will run on CPU and may be slow.")
    return device


def make_loader_kwargs(num_workers: int, device: torch.device) -> dict:
    # num_workers=0 is the safest default on Windows.
    return {
        "num_workers": max(0, int(num_workers)),
        "pin_memory": device.type == "cuda",
        "persistent_workers": bool(num_workers > 0),
    }


def check_dataset_root(data_root: Path) -> None:

    required = [
        data_root / "classification_task" / "train",
        data_root / "classification_task" / "test",
    ]

    missing = [str(p) for p in required if not p.exists()]

    if missing:
        msg = "Dataset folders missing:\n  - " + "\n  - ".join(missing)
        raise FileNotFoundError(msg)


def save_checkpoint(path: Path, model: nn.Module, **metadata) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), **metadata}, path)
    print(f"Saved checkpoint: {path}")


def load_checkpoint(path: Path, model: nn.Module, device: torch.device) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\nTrain the relevant model first."
        )
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # Compatibility with older PyTorch versions.
        checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint


def make_amp_tools(device: torch.device):
    amp_enabled = device.type == "cuda"
    # These APIs remain available across commonly used PyTorch 2.x versions.
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    return amp_enabled, scaler


# -----------------------------------------------------------------------------
# Classification: EfficientNet-B1
# -----------------------------------------------------------------------------

def get_classification_transforms(train: bool):
    ops = [transforms.Resize((CLASS_SIZE, CLASS_SIZE))]
    if train:
        # Mild augmentation only. Avoid vertical flipping for anatomical images.
        ops += [
            transforms.RandomRotation(degrees=8),
            transforms.RandomAffine(degrees=0, translate=(0.04, 0.04), scale=(0.96, 1.04)),
            transforms.ColorJitter(brightness=0.10, contrast=0.10),
        ]
    ops += [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(ops)


def build_classifier(pretrained: bool = True, num_classes: int = 4) -> nn.Module:
    weights = EfficientNet_B1_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b1(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def classification_loaders(
    data_root: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    val_fraction: float = 0.15,
    seed: int = 42,
):
    train_dir = data_root / "classification_task" / "train"
    test_dir = data_root / "classification_task" / "test"

    # Separate dataset objects allow different transforms for train and validation.
    train_aug_ds = datasets.ImageFolder(train_dir, transform=get_classification_transforms(True))
    train_eval_ds = datasets.ImageFolder(train_dir, transform=get_classification_transforms(False))
    test_ds = datasets.ImageFolder(test_dir, transform=get_classification_transforms(False))

    found_classes = set(train_aug_ds.classes)
    if found_classes != CLASS_NAMES_EXPECTED:
        raise ValueError(
            f"Expected class folders {sorted(CLASS_NAMES_EXPECTED)}, found {train_aug_ds.classes}. "
            "Check classification_task/train."
        )
    if train_aug_ds.classes != test_ds.classes:
        raise ValueError(
            f"Train/test class folder order differs: {train_aug_ds.classes} vs {test_ds.classes}"
        )

    targets = np.asarray(train_aug_ds.targets)
    indices = np.arange(len(targets))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_fraction,
        random_state=seed,
        stratify=targets,
    )

    loader_kwargs = make_loader_kwargs(num_workers, device)
    train_loader = DataLoader(
        Subset(train_aug_ds, train_idx.tolist()),
        batch_size=batch_size,
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        Subset(train_eval_ds, val_idx.tolist()),
        batch_size=batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    return train_loader, val_loader, test_loader, train_aug_ds.classes


def run_classifier_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    amp_enabled: bool = False,
    scaler=None,
    freeze_features: bool = False,
) -> Tuple[float, np.ndarray, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    if training and freeze_features:
        # Keep pretrained backbone BatchNorm running statistics fixed while frozen.
        model.features.eval()
    running_loss = 0.0
    all_targets: List[int] = []
    all_predictions: List[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, labels)

            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

        running_loss += loss.item() * images.size(0)
        predictions = logits.argmax(dim=1)
        all_targets.extend(labels.detach().cpu().numpy().tolist())
        all_predictions.extend(predictions.detach().cpu().numpy().tolist())

    mean_loss = running_loss / max(1, len(loader.dataset))
    return mean_loss, np.asarray(all_targets), np.asarray(all_predictions)


def print_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: Sequence[str], title: str):
    print(f"\n{title}")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    print(f"Macro precision: {p:.4f} | Macro recall: {r:.4f} | Macro F1: {f1:.4f}")
    print("\nClassification report:")
    print(
        classification_report(
            y_true, y_pred, target_names=list(classes), zero_division=0, digits=4
        )
    )
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_true, y_pred))


def train_classifier(
    data_root: Path,
    output_dir: Path,
    device: torch.device,
    batch_size: int = 16,
    epochs: int = 25,
    freeze_epochs: int = 3,
    patience: int = 6,
    num_workers: int = 0,
    val_fraction: float = 0.15,
    seed: int = 42,
):
    print("\n========== TRAINING CLASSIFIER: EfficientNet-B1 ==========")
    train_loader, val_loader, test_loader, classes = classification_loaders(
        data_root, batch_size, num_workers, device, val_fraction, seed
    )
    print(f"Classes/index order: {dict(enumerate(classes))}")
    print(
        f"Train samples: {len(train_loader.dataset)} | "
        f"Validation samples: {len(val_loader.dataset)} | "
        f"Official test samples: {len(test_loader.dataset)}"
    )

    model = build_classifier(pretrained=True, num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    amp_enabled, scaler = make_amp_tools(device)

    # Stage 1: freeze convolutional backbone and train the new four-class head.
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    optimizer = torch.optim.AdamW(
        model.classifier.parameters(), lr=1e-3, weight_decay=1e-4
    )

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    checkpoint_path = output_dir / "efficientnet_b1_classifier_best.pt"

    for epoch in range(1, epochs + 1):
        if epoch == freeze_epochs + 1:
            print("\nUnfreezing EfficientNet-B1 backbone for fine-tuning...")
            for parameter in model.features.parameters():
                parameter.requires_grad = True
            optimizer = torch.optim.AdamW(
                [
                    {"params": model.features.parameters(), "lr": 1e-5},
                    {"params": model.classifier.parameters(), "lr": 1e-4},
                ],
                weight_decay=1e-4,
            )

        train_loss, _, _ = run_classifier_epoch(
            model, train_loader, criterion, device, optimizer, amp_enabled, scaler,
            freeze_features=(epoch <= freeze_epochs),
        )
        val_loss, y_val, pred_val = run_classifier_epoch(
            model, val_loader, criterion, device
        )
        val_acc = accuracy_score(y_val, pred_val)
        _, _, val_f1, _ = precision_recall_fscore_support(
            y_val, pred_val, average="macro", zero_division=0
        )
        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} "
            f"| val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
            save_checkpoint(
                checkpoint_path,
                model,
                classes=list(classes),
                input_size=CLASS_SIZE,
                best_val_loss=float(best_val_loss),
            )
        elif epoch > freeze_epochs:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Official test set is evaluated only after model selection is complete.
    test_loss, y_test, pred_test = run_classifier_epoch(
        model, test_loader, criterion, device
    )
    print(f"\nOfficial classification test loss: {test_loss:.4f}")
    print_classification_metrics(y_test, pred_test, classes, "CLASSIFICATION TEST RESULTS")
    return checkpoint_path


# -----------------------------------------------------------------------------
# Inference: classify MRI image using saved EfficientNet-B1
# -----------------------------------------------------------------------------

def classify_one_image(
    image_path: Path,
    model: nn.Module,
    classes: Sequence[str],
    device: torch.device,
) -> Tuple[str, Dict[str, float]]:
    image = Image.open(image_path).convert("RGB")
    image = image.resize((CLASS_SIZE, CLASS_SIZE), resample=Image.Resampling.BILINEAR)
    tensor = transforms.ToTensor()(image)
    tensor = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)(tensor).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
    predicted_index = int(np.argmax(probabilities))
    probability_map = {name: float(probabilities[i]) for i, name in enumerate(classes)}
    return classes[predicted_index], probability_map



def predict(
    image_path: Path,
    output_dir: Path,
    checkpoint_dir: Path,
    device: torch.device,
):

    if not image_path.exists():
        raise FileNotFoundError(
            f"Input image not found: {image_path}"
        )

    # Load saved classification checkpoint
    cls_ckpt_path = (
        checkpoint_dir /
        "efficientnet_b1_classifier_best.pt"
    )

    cls_model = build_classifier(
        pretrained=False,
        num_classes=4
    ).to(device)

    cls_ckpt = load_checkpoint(
        cls_ckpt_path,
        cls_model,
        device
    )

    classes = cls_ckpt["classes"]

    # Classify MRI
    predicted_class, probabilities = classify_one_image(
        image_path,
        cls_model,
        classes,
        device
    )

    # Get highest probability
    highest_probability = max(probabilities.values()) * 100

    print("\n========== CLASSIFICATION RESULT ==========")

    print("Image:", image_path.name)

    print("Predicted Class:", predicted_class.upper())

    print(
        f"Highest Probability: {highest_probability:.2f}%"
    )

    print("===========================================")


def run_train_all(args, device: torch.device):

    data_root = Path(args.data_dir).expanduser().resolve()

    output_dir = Path(args.output_dir).expanduser().resolve()

    check_dataset_root(data_root)

    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)

    train_classifier(
        data_root=data_root,
        output_dir=output_dir,
        device=device,
        batch_size=args.class_batch_size,
        epochs=args.class_epochs,
        freeze_epochs=args.freeze_class_epochs,
        patience=args.class_patience,
        num_workers=args.workers,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )

    print("\nClassification training complete.")
    print("Checkpoint directory:", output_dir)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train BRISC2025 EfficientNet-B1 classification model."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_training_arguments(sub):
        sub.add_argument("--data-dir", required=True, help="Path to the brisc2025 dataset root")
        sub.add_argument("--output-dir", default="outputs", help="Directory for checkpoints")
        sub.add_argument("--workers", type=int, default=0, help="DataLoader workers; use 0 on Windows initially")
        sub.add_argument("--val-fraction", type=float, default=0.15)
        sub.add_argument("--seed", type=int, default=42)

    all_parser = subparsers.add_parser("train-all", help="Train classifier model only (EfficientNet-B1)")
    add_training_arguments(all_parser)
    all_parser.add_argument("--class-batch-size", type=int, default=16)
    all_parser.add_argument("--class-epochs", type=int, default=25)
    all_parser.add_argument("--freeze-class-epochs", type=int, default=3)
    all_parser.add_argument("--class-patience", type=int, default=6)

    cls_parser = subparsers.add_parser("train-classifier", help="Train only EfficientNet-B1 classifier")
    add_training_arguments(cls_parser)
    cls_parser.add_argument("--batch-size", type=int, default=16)
    cls_parser.add_argument("--epochs", type=int, default=25)
    cls_parser.add_argument("--freeze-epochs", type=int, default=3)
    cls_parser.add_argument("--patience", type=int, default=6)

    pred_parser = subparsers.add_parser("predict", help="Classify one MRI image using saved EfficientNet-B1")
    pred_parser.add_argument("--image", required=True, help="Path to one MRI image")
    pred_parser.add_argument("--checkpoint-dir", default="outputs")
    pred_parser.add_argument("--output-dir", default="predictions")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    device = get_device()

    if args.command == "train-all":
        run_train_all(args, device)
    elif args.command == "train-classifier":
        data_root = Path(args.data_dir).expanduser().resolve()
        check_dataset_root(data_root)
        output_dir = Path(args.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        set_seed(args.seed)
        train_classifier(
            data_root, output_dir, device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            freeze_epochs=args.freeze_epochs,
            patience=args.patience,
            num_workers=args.workers,
            val_fraction=args.val_fraction,
            seed=args.seed,
        )

    elif args.command == "predict":
        predict(
            image_path=Path(args.image).expanduser().resolve(),
            output_dir=Path(args.output_dir).expanduser().resolve(),
            checkpoint_dir=Path(args.checkpoint_dir).expanduser().resolve(),
            device=device,
        )
    else:
        parser.error("Unknown command")


if __name__ == "__main__":
    main()
