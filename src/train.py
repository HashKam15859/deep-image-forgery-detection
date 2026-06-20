import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from dataset import PatchDataset
from model import SRMResNet
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEBUG = True
CONFIG = {
    "debug": {
        "dataset_size": 200,
        "patches_per_image": 2,
        "batch_size": 4,
        "epochs": 2,
        "max_batches": 10,
    },
    "full": {
        "dataset_size": None,
        "patches_per_image": 8,
        "batch_size": 32,
        "epochs": 20,
        "max_batches": None,
    },
}
cfg = CONFIG["debug"] if DEBUG else CONFIG["full"]

val_dataset = PatchDataset(
    root_dir="data2/casia/val",
    patch_size=64,
    patches_per_image=cfg["patches_per_image"],
    max_samples=cfg["dataset_size"],  # debug control
)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=0)


def validate(model, loader):
    model.eval()

    all_preds, all_labels, all_scores = [], [], []

    correct, total = 0, 0
    with torch.no_grad():
        for patches, labels in loader:
            patches = patches.to(DEVICE)
            labels = labels.to(DEVICE).float()

            B, K, C, H, W = patches.shape
            patches = patches.view(B * K, C, H, W)

            outputs = model(patches)
            probs = torch.sigmoid(outputs)

            # Reshape back to (B, K)
            probs = probs.view(B, K)

            # Aggregation
            image_scores = probs.mean(dim=1)
            preds = (image_scores > 0.5).float()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_scores.extend(image_scores.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    # ROC-AUC
    try:
        auc = roc_auc_score(all_labels, all_scores)
    except:
        auc = 0.0  # fallback if edge case
    return acc, precision, recall, f1, auc


def train():
    dataset = PatchDataset(
        root_dir="data2/casia/train",
        patch_size=64,
        patches_per_image=cfg["patches_per_image"],
        max_samples=cfg["dataset_size"],
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=4,  # keep 0 in debug
    )

    model = SRMResNet().to(DEVICE)

    # Class Balancing
    num_authentic = sum(1 for l in dataset.labels if l == 0)
    num_tampered = sum(1 for l in dataset.labels if l == 1)

    pos_weight = torch.tensor([num_authentic / num_tampered]).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=2, factor=0.5
    )

    best_acc = 0
    patience = 3
    counter = 0

    for epoch in range(cfg["epochs"]):
        model.train()
        total_loss = 0
        for batch_idx, (patches, labels) in enumerate(loader):

            if cfg["max_batches"] and batch_idx >= cfg["max_batches"]:
                break
            patches = patches.to(DEVICE)
            labels = labels.to(DEVICE).float()

            B, K, C, H, W = patches.shape
            if epoch == 0 and batch_idx == 0:
                print("Patch batch shape: ", patches.shape)
                print("Labels shape: ", labels.shape)

            # Flatten patches
            patches = patches.view(B * K, C, H, W)
            outputs = model(patches)
            outputs = outputs.view(B, K)
            image_logits = outputs.mean(dim=1)

            if epoch == 0 and batch_idx == 0:
                print("Output shape: ", outputs.shape)
            loss = criterion(image_logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            # Prints batch loss
            if batch_idx % 10 == 0:
                print(f"Batch {batch_idx}, Loss: {loss.item():.4f}")

        # Epoch Summary
        num_batches = batch_idx + 1
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1}, Avg Loss: {avg_loss:.4f}")
        val_acc, val_prec, val_rec, val_f1, val_auc = validate(model, val_loader)
        print(
            f"Val Acc: {val_acc:.4f} | Prec: {val_prec:.4f} | Rec: {val_rec:.4f} | F1: {val_f1:.4f} | AUC: {val_auc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            counter = 0
            torch.save(model.state_dict(), "best_model.pth")
        else:
            counter += 1
            if counter >= patience:
                print("Early stopping triggered")
                break


if __name__ == "__main__":
    train()
