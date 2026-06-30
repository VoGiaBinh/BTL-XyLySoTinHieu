import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from utils.audio_transform import preprocess

# Tên 10 lớp ESC-10 theo thứ tự (index 0-9)
ESC10_CLASSES = [
    'dog',            # 0
    'rooster',        # 1
    'rain',           # 2
    'sea_waves',      # 3
    'crackling_fire', # 4
    'crickets',       # 5
    'chirping_birds', # 6
    'water_drops',    # 7
    'wind',           # 8
    'thunderstorm',   # 9
]


class ESC10Dataset(Dataset):
    """
    Dataset loader cho ESC-10 (tập con của ESC-50).

    ESC-50 chia sẵn thành 5 fold (fold 1-5).
    Quy ước chuẩn: dùng fold 5 làm test, fold 1-4 làm train.

    Cấu trúc thư mục cần có:
        dataset/ESC-50/
            audio/           <- tất cả file .wav
            meta/
                esc50.csv    <- metadata: filename, fold, target, category, esc10, ...
    """

    def __init__(self, root: str, split: str = 'train', augment: bool = False):
        """
        Args:
            root    : Đường dẫn đến thư mục ESC-50 (chứa audio/ và meta/)
            split   : 'train' hoặc 'test'
            augment : True → thêm nhiễu và frequency masking (chỉ dùng khi train)
        """
        self.audio_dir = os.path.join(root, 'audio')
        self.augment   = augment

        # Đọc metadata
        meta_path = os.path.join(root, 'meta', 'esc50.csv')
        df = pd.read_csv(meta_path)

        # Lọc chỉ lấy ESC-10 (cột esc10 == True)
        df = df[df['esc10'] == True].reset_index(drop=True)

        # Chia train/test theo fold
        # Fold 5 → test | Fold 1-4 → train
        if split == 'train':
            df = df[df['fold'] != 5].reset_index(drop=True)
        elif split == 'test':
            df = df[df['fold'] == 5].reset_index(drop=True)
        else:
            raise ValueError(f"split phải là 'train' hoặc 'test', nhận được: '{split}'")

        self.file_paths = df['filename'].tolist()
        self.labels     = df['target'].tolist()

        # ESC-10 dùng target gốc từ ESC-50 (các số không liên tục 0-49)
        # Cần remap về 0-9 để dùng với CrossEntropyLoss
        unique_targets = sorted(df['target'].unique())
        self.target_map = {orig: new for new, orig in enumerate(unique_targets)}
        self.labels     = [self.target_map[t] for t in self.labels]

        print(f"[Dataset] split='{split}' | Số mẫu: {len(self.file_paths)} | "
              f"Augment: {augment}")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = os.path.join(self.audio_dir, self.file_paths[idx])
        label     = self.labels[idx]

        # Tiền xử lý: load → (nhiễu) → Mel Spectrogram → tensor
        mel_tensor = preprocess(file_path, augment=self.augment)

        return mel_tensor, torch.tensor(label, dtype=torch.long)
