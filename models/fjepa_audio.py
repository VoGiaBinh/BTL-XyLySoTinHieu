import torch
import torch.nn as nn


class AudioEncoder(nn.Module):
    """
    Bộ mã hóa CNN cho Mel Spectrogram.

    Input:  (B, 1, 128, T)  — B ảnh grayscale, 128 dải Mel, T frames thời gian
    Output: (B, 256, H', W') — Feature map sau downsampling

    Kiến trúc: 4 khối Conv2D với BatchNorm + ReLU + MaxPool
    Mỗi MaxPool giảm đôi kích thước không gian.
    """

    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            # Khối 1: 1 → 32 kênh
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 128×T → 64×(T/2)

            # Khối 2: 32 → 64 kênh
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 64×(T/2) → 32×(T/4)

            # Khối 3: 64 → 128 kênh
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 32×(T/4) → 16×(T/8)

            # Khối 4: 128 → 256 kênh
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 16×(T/8) → 8×(T/16)
        )

    def forward(self, x):
        return self.encoder(x)


class FreqRobustClassifier(nn.Module):
    """
    Mô hình phân loại âm thanh bền vững với nhiễu dựa trên Mel Spectrogram.

    Ưu điểm:
      - Xử lý tín hiệu trong miền tần số (Mel Spectrogram) thay vì waveform thô
      - Frequency Masking tăng tính bền vững với các dạng nhiễu tần số

    Pipeline:
      Input Mel → AudioEncoder (CNN) → Global Avg Pool → FC Layers → Logits
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.3):
        super().__init__()

        self.encoder = AudioEncoder()

        # Global Average Pooling: (B, 256, H', W') → (B, 256)
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Fully Connected phân loại
        self.classifier = nn.Sequential(
            nn.Flatten(),                          # (B, 256, 1, 1) → (B, 256)
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),           # (B, 128) → (B, 10)
        )

    def forward(self, x):
        """
        Args:
            x: Tensor shape (B, 1, 128, T) — Mel Spectrogram
        Returns:
            logits: Tensor shape (B, num_classes) — chưa qua Softmax
        """
        features = self.encoder(x)   # (B, 256, H', W')
        pooled   = self.gap(features) # (B, 256, 1, 1)
        logits   = self.classifier(pooled)  # (B, 10)
        return logits
