import torch
import torch.nn.functional as F
from models.fjepa_audio import FreqRobustClassifier
from utils.audio_transform import N_MELS


def debug_pipeline():
    """
    Kiểm tra toàn bộ pipeline chạy đúng trên CPU với dữ liệu giả.
    Chạy file này TRƯỚC khi train để chắc chắn mọi thứ kết nối đúng.
    Không cần dataset hay GPU.
    """
    print("=" * 55)
    print("  DEBUG: Kiểm tra pipeline F-JEPA Audio trên CPU")
    print("=" * 55)

    device = torch.device("cpu")

    try:
        # Bước 1: Tạo tensor giả thay thế Mel Spectrogram thực
        print("\n[1/4] Tạo tensor giả (giả lập Mel Spectrogram)...")
        batch_size = 4
        T_frames   = 173  # ~4 giây với hop_length=512, sr=22050

        # Shape: (B, 1, N_MELS, T_frames) — đúng định dạng đầu vào model
        dummy_mel = torch.rand(batch_size, 1, N_MELS, T_frames)
        print(f"    Shape đầu vào: {tuple(dummy_mel.shape)}  ✅")

        # Bước 2: Khởi tạo model
        print("\n[2/4] Khởi tạo FreqRobustClassifier...")
        model = FreqRobustClassifier(num_classes=10).to(device)
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"    Số tham số: {total_params:,}  ✅")

        # Bước 3: Forward pass
        print("\n[3/4] Chạy Forward pass...")
        model.train()
        logits = model(dummy_mel)
        print(f"    Shape đầu ra (logits): {tuple(logits.shape)}  ✅")
        assert logits.shape == (batch_size, 10), \
            f"Sai shape! Mong đợi ({batch_size}, 10), nhận được {logits.shape}"

        # Bước 4: Tính loss và backward
        print("\n[4/4] Tính Loss + Backward (kiểm tra gradient)...")
        dummy_labels = torch.randint(0, 10, (batch_size,))
        loss = F.cross_entropy(logits, dummy_labels)
        loss.backward()
        print(f"    Loss khởi tạo: {loss.item():.4f}  ✅")
        print(f"    Gradient tính được thành công  ✅")

        # Tổng kết
        print("\n" + "=" * 55)
        print("  THÀNH CÔNG! Pipeline hoạt động đúng.")
        print("  Bạn có thể chạy train.py sau khi có dataset.")
        print("=" * 55)

    except Exception as e:
        print(f"\n  [LỖI] {e}")
        print("  Kiểm tra lại các file trong models/ và utils/")


if __name__ == "__main__":
    debug_pipeline()