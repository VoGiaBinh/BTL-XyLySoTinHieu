import torch
import librosa
import numpy as np

# ==================== CẤU HÌNH CHUNG ====================
SAMPLE_RATE = 22050      # Hz — tần số lấy mẫu chuẩn
DURATION    = 4.0        # Giây — độ dài mỗi clip
N_MELS      = 128        # Số dải Mel (trục tần số)
HOP_LENGTH  = 512        # Bước nhảy STFT (ảnh hưởng trục thời gian)
N_FFT       = 1024       # Kích thước cửa sổ FFT


def load_audio(file_path: str) -> np.ndarray:
    """
    Bước 1: Tải file .wav và chuẩn hóa độ dài.
    Luôn trả về mảng numpy với đúng DURATION giây tại SAMPLE_RATE.
    """
    wave, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True, duration=DURATION)

    # Đảm bảo đủ độ dài: padding nếu ngắn hơn, cắt nếu dài hơn
    target_len = int(SAMPLE_RATE * DURATION)
    if len(wave) < target_len:
        wave = np.pad(wave, (0, target_len - len(wave)), mode='constant')
    else:
        wave = wave[:target_len]

    return wave  # shape: (target_len,)


def add_gaussian_noise(wave: np.ndarray, snr_db: float) -> np.ndarray:
    """
    Bước 2 (tùy chọn): Thêm nhiễu Gaussian trắng vào tín hiệu.

    SNR (Signal-to-Noise Ratio) tính bằng dB:
      - snr_db cao (vd: 20dB) → nhiễu nhỏ, gần như không nghe thấy
      - snr_db thấp (vd: 0dB)  → nhiễu to bằng tín hiệu, rất khó nghe

    Công thức:
      SNR_linear = 10^(SNR_dB / 10)
      sigma_noise = sqrt(P_signal / SNR_linear)
    """
    signal_power = np.mean(wave ** 2)
    snr_linear   = 10 ** (snr_db / 10.0)
    noise_power  = signal_power / snr_linear
    noise        = np.random.normal(0, np.sqrt(noise_power), size=wave.shape)
    return (wave + noise).astype(np.float32)


def wave_to_mel(wave: np.ndarray) -> np.ndarray:
    """
    Bước 3: Biến đổi tín hiệu 1D → Mel Spectrogram 2D.

    Pipeline:
      Waveform → STFT (Short-Time Fourier Transform)
               → Mel Filterbank (ánh xạ tần Hz → thang Mel)
               → Log scale (dB) để giống cảm nhận tai người
               → Normalize về [0, 1]

    Kết quả: mảng 2D shape (N_MELS, T_frames) — như ảnh grayscale
    """
    mel = librosa.feature.melspectrogram(
        y=wave,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )

    # Chuyển sang thang dB (log scale)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Normalize về [0, 1] để ổn định training
    mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-6)

    return mel_norm.astype(np.float32)  # shape: (128, T_frames)


def apply_freq_mask(mel: np.ndarray, num_masks: int = 1, max_width: int = 20) -> np.ndarray:
    """
    Frequency Masking — che ngẫu nhiên một số dải tần số trong Mel Spectrogram.

    Mô phỏng tình huống một số dải tần bị nhiễu che khuất hoàn toàn.
    Kỹ thuật này được gọi là SpecAugment (Park et al., 2019).
    """
    mel = mel.copy()
    n_mels = mel.shape[0]

    for _ in range(num_masks):
        width = np.random.randint(1, max_width + 1)
        start = np.random.randint(0, max_mels - width + 1) if (max_mels := n_mels - width) > 0 else 0
        mel[start: start + width, :] = 0.0

    return mel


def preprocess(file_path: str, augment: bool = False, snr_db: float = None) -> torch.Tensor:
    """
    Pipeline đầy đủ: file .wav → tensor sẵn sàng đưa vào model.

    augment=True  → Thêm nhiễu Gaussian + Frequency Masking (dùng khi training)
    augment=False → Chỉ load và chuyển Mel (dùng khi inference / evaluation)

    Trả về tensor shape: (1, N_MELS, T_frames) — 1 kênh như ảnh grayscale
    """
    wave = load_audio(file_path)

    if augment:
        # Chọn SNR ngẫu nhiên trong khoảng 5~20 dB nếu không chỉ định
        snr = snr_db if snr_db is not None else np.random.uniform(5, 20)
        wave = add_gaussian_noise(wave, snr_db=snr)

    mel = wave_to_mel(wave)

    if augment:
        mel = apply_freq_mask(mel, num_masks=1, max_width=15)

    # Thêm chiều kênh: (H, W) → (1, H, W)
    mel_tensor = torch.tensor(mel).unsqueeze(0)
    return mel_tensor
