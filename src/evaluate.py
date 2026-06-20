import torch    
from torch.utils.data import DataLoader
from dataset import PatchDataset
from model import SRMResNet

import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

#Config
MODEL_PATH = "src\\model.pth"
DATA_PATH = "data\\test"
OUTPUT_DIR = "evaluation_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 8
PATCHES_PER_IMAGE = 6
THRESHOLD = 5


def load_model():
    model = SRMResNet().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model

def evaluate():
    dataset = PatchDataset(
        root_dir=DATA_PATH, 
        patch_size=64, 
        patches_per_image=PATCHES_PER_IMAGE
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    model = load_model()

    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for patches, labels in loader:
            patches = patches.to(DEVICE)
            labels = labels.to(DEVICE).float()

            B, K, C, H, W = patches.shape
            patches = patches.view(B*K, C, H, W)
            outputs = model(patches)
            probs = torch.sigmoid(outputs).view(B, K)

            # Top K-aggregation
            k = max(1, int(0.2*K))
            topk_vals, _ = torch.topk(probs, k, dim=1)
            image_scores = topk_vals.mean(dim=1)
            preds = (image_scores > THRESHOLD).float()
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(image_scores.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)

# Visualization
def plot_confusion_matrix(labels, preds):
    cm = confusion_matrix(labels, preds)
    
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=["Authentic", "Tampered"], 
                yticklabels=["Authentic", "Tampered"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")

    plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png")
    plt.close()

def plot_roc(labels, probs):
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC= {roc_auc:.3f}")
    plt.plot([0,1], [0,1], linestyle='--')
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.legend()

    plt.savefig(f"{OUTPUT_DIR}/roc_curve.png")
    plt.close()

def plot_pr(labels, probs):
    precision, recall, _ = precision_recall_curve(labels, probs)
    
    plt.figure()
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")

    plt.savefig(f"{OUTPUT_DIR}/pr_curve.png")

def save_report(labels, preds):
    report = classification_report(labels, preds)

    with open(f"{OUTPUT_DIR}/classification_report.txt", "w") as f:
        f.write(report)


def save_predictions(labels, probs):
    import  pandas as pd
    df = pd.DataFrame({"label": labels,
                       "score": probs})
    df.to_csv(f"{OUTPUT_DIR}/predictions.csv", index=False)


if __name__ == "__main__":
    labels, preds, probs = evaluate()
    plot_confusion_matrix(labels, preds)
    plot_roc(labels, probs)
    plot_pr(labels, probs)
    save_report(labels, preds)
    save_predictions(labels, probs)

    print("Evaluation complete.")
