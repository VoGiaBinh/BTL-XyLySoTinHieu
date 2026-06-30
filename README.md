# F-JEPA Audio — Phân loại âm thanh trong môi trường có nhiễu

Đồ án môn học Xử lý tín hiệu số.  
Phân loại âm thanh môi trường (Environmental Sound Classification) sử dụng Mel Spectrogram kết hợp kiến trúc CNN bền vững với nhiễu — lấy cảm hứng từ triết lý miền tần số của F-JEPA.

---

## Tính năng nổi bật

- **Xử lý miền tần số**: STFT → Mel Filterbank → Log-scale Spectrogram
- **Noise Augmentation**: Thêm nhiễu Gaussian và Frequency Masking để tăng độ bền vững
- **Kiến trúc CNN nhẹ**: ~500K tham số, chạy tốt trên GPU GTX 1650 (4GB)
- **Mixed Precision Training**: Tối ưu VRAM với `torch.cuda.amp`
- **Đánh giá đầy đủ**: Accuracy, F1-score, Confusion Matrix

---

## Dataset: ESC-10 (tập con của ESC-50)

| Thông số | Giá trị |
|---|---|
| Số lớp | 10 lớp âm thanh môi trường |
| Số mẫu | 400 clip (40 clip × 10 lớp) |
| Độ dài | 5 giây / clip |
| Nguồn | [ESC-50 GitHub](https://github.com/karolpiczak/ESC-50) |

**10 lớp:** `dog`, `rooster`, `rain`, `sea_waves`, `crackling_fire`, `crickets`, `chirping_birds`, `water_drops`, `wind`, `thunderstorm`

---

## Cấu trúc Repository

```
├── models/
│   └── fjepa_audio.py      # CNN Encoder + Classifier
├── utils/
│   ├── audio_transform.py  # STFT, Mel Spectrogram, Noise Augmentation
│   └── dataset.py          # ESC-10 Dataset Loader
├── train.py                # Script huấn luyện
├── evaluate.py             # Đánh giá + Confusion Matrix
├── inference.py            # Phân loại file .wav bất kỳ
├── debug_local.py          # Kiểm tra pipeline trên CPU
└── requirements.txt
```

---

## Hướng dẫn sử dụng

### 1. Cài môi trường
```bash
conda create -n fjepa-audio python=3.10
conda activate fjepa-audio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install librosa matplotlib scikit-learn pandas tqdm
```

### 2. Chuẩn bị dataset
Tải ESC-50 từ [GitHub](https://github.com/karolpiczak/ESC-50/archive/master.zip), giải nén vào:
```
dataset/ESC-50/
    audio/       <- tất cả file .wav
    meta/
        esc50.csv
```

### 3. Kiểm tra pipeline (không cần dataset)
```bash
python debug_local.py
```

### 4. Huấn luyện
```bash
python train.py
```

### 5. Đánh giá
```bash
python evaluate.py
```

### 6. Phân loại file âm thanh bất kỳ
```bash
python inference.py path/to/your/audio.wav
```

---

## Công nghệ sử dụng

- Python 3.10, PyTorch 2.x
- librosa (STFT, Mel Filterbank)
- Dataset: ESC-50 / ESC-10 benchmark
- GPU: NVIDIA GTX 1650 (CUDA 11.8)
