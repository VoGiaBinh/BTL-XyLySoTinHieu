import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from torch.utils.data import DataLoader

from models.fjepa_audio import FreqRobustClassifier
from utils.dataset import ESC10Dataset, ESC10_CLASSES

DATASET_ROOT = "dataset/ESC-50"
MODEL_PATH   = "best_model.pth"
BATCH_SIZE   = 32


def run_evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model đã train
    model = FreqRobustClassifier(num_classes=10).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print(f"[Evaluate] Đã nạp model từ: {MODEL_PATH}")

    test_dataset = ESC10Dataset(DATASET_ROOT, split='test', augment=False)
    test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for mel, labels in test_loader:
            mel    = mel.to(device)
            logits = model(mel)
            preds  = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Accuracy tổng
    acc = 100.0 * (all_preds == all_labels).sum() / len(all_labels)
    print(f"\n{'='*50}")
    print(f"  Accuracy tổng: {acc:.2f}%")
    print(f"{'='*50}\n")

    # Báo cáo chi tiết từng lớp
    print(classification_report(all_labels, all_preds,
                                target_names=ESC10_CLASSES))

    # Vẽ Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=ESC10_CLASSES)
    disp.plot(ax=ax, colorbar=True, cmap='Blues', xticks_rotation=45)
    ax.set_title("Confusion Matrix — F-JEPA Audio Classifier", fontsize=14)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("Đã lưu Confusion Matrix → confusion_matrix.png")
    plt.show()


if __name__ == "__main__":
    run_evaluate()
