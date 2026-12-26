import argparse
import os
import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import FashionCNN


def get_loaders(batch_size: int):
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    train_ds = datasets.FashionMNIST("./data", train=True, download=True, transform=train_transform)
    val_ds = datasets.FashionMNIST("./data", train=False, download=True, transform=val_transform)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False),
    )


def train(
    lr: float = 1e-3,
    epochs: int = 10,
    batch_size: int = 64,
    dropout: float = 0.25,
    weight_decay: float = 1e-4,
    register_name: str = "FashionCNN",
    nested: bool = False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = get_loaders(batch_size)

    model = FashionCNN(dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    mlflow.set_experiment("fashion-mnist-pytorch")
    with mlflow.start_run(
        run_name=f"aug_lr={lr:.4f}_bs={batch_size}_do={dropout:.2f}",
        nested=nested,
    ):
        mlflow.log_params({
            "lr": lr,
            "epochs": epochs,
            "batch_size": batch_size,
            "dropout": dropout,
            "weight_decay": weight_decay,
            "augmentation": "RandomHorizontalFlip+RandomAffine",
            "device": str(device),
        })

        best_acc = 0.0
        checkpoint_path = "best_fashion_model.pt"

        for epoch in range(1, epochs + 1):
            model.train()
            train_loss = 0.0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * x.size(0)
            train_loss /= len(train_loader.dataset)

            model.eval()
            correct, total, val_loss = 0, 0, 0.0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    out = model(x)
                    val_loss += criterion(out, y).item() * x.size(0)
                    correct += (out.argmax(dim=1) == y).sum().item()
                    total += y.size(0)
            val_loss /= len(val_loader.dataset)
            val_acc = correct / total

            mlflow.log_metrics(
                {"train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc},
                step=epoch,
            )
            print(
                f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
            )

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.state_dict(), checkpoint_path)

        mlflow.log_metric("best_val_acc", best_acc)

        example_input = np.zeros((1, 1, 28, 28), dtype=np.float32)
        try:
            mlflow.pytorch.log_model(
                model,
                name="model",
                input_example=example_input,
                registered_model_name=register_name,
            )
        except Exception as e:
            print(f"Warning: MLflow log_model failed ({e}). Saving checkpoint artifact only.")

        if os.path.exists(checkpoint_path):
            mlflow.log_artifact(checkpoint_path)

        print(f"Saved best model with val_acc={best_acc:.4f}")
        return best_acc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    args = p.parse_args()
    train(args.lr, args.epochs, args.batch_size, args.dropout, args.weight_decay)