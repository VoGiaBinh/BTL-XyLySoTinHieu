import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import os

from models.fjepa_audio import FreqRobustClassifier
from utils.dataset import ESC10Dataset

# ==================== CẤU HÌNH TRAINING ====================
DATASET_ROOT = "dataset/ESC-50"
BATCH_SIZE   = 32
EPOCHS       = 40
LR           = 1e-3
NUM_CLASSES  = 10
SAVE_PATH    = "best_model.pth"


def train():
    # 1. Thiết bị (GPU nếu có, CPU nếu không)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Training] Sử dụng thiết bị: {device}")
    if device.type == "cuda":
        print(f"[Training] GPU: {torch.cuda.get_device_name(0)}")

    # 2. Dataset & DataLoader
    train_dataset = ESC10Dataset(DATASET_ROOT, split='train', augment=True)
    test_dataset  = ESC10Dataset(DATASET_ROOT, split='test',  augment=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=2, pin_memory=True)

    # 3. Model, Loss, Optimizer, Scheduler
    model     = FreqRobustClassifier(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler    = GradScaler()  # Mixed Precision Training

    # Đếm số tham số
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] Tổng số tham số: {total_params:,}")

    best_acc = 0.0

    # 4. Vòng lặp training
    for epoch in range(1, EPOCHS + 1):
        # --- TRAIN PHASE ---
        model.train()
        train_loss = 0.0
        correct    = 0
        total      = 0

        for mel, labels in train_loader:
            mel, labels = mel.to(device), labels.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast('cuda'):  # Mixed Precision
                logits = model(mel)
                loss   = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            preds      = logits.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += labels.size(0)

        train_acc  = 100.0 * correct / total
        avg_loss   = train_loss / len(train_loader)

        # --- VALIDATION PHASE ---
        val_acc = evaluate(model, test_loader, device)

        scheduler.step()

        # Lưu model tốt nhất
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)
            saved_marker = " ✅ Đã lưu!"
        else:
            saved_marker = ""

        print(f"Epoch [{epoch:>2}/{EPOCHS}] | "
              f"Loss: {avg_loss:.4f} | "
              f"Train Acc: {train_acc:.1f}% | "
              f"Val Acc: {val_acc:.1f}%"
              f"{saved_marker}")

    print(f"\n[Xong!] Accuracy tốt nhất trên tập test: {best_acc:.1f}%")
    print(f"[Xong!] Model đã lưu tại: {SAVE_PATH}")


def evaluate(model, loader, device):
    """Tính accuracy trên loader cho sẵn."""
    model.eval()
    correct = 0
    total   = 0

    with torch.no_grad():
        for mel, labels in loader:
            mel, labels = mel.to(device), labels.to(device)
            logits = model(mel)
            preds  = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    return 100.0 * correct / total


if __name__ == "__main__":
    train()
