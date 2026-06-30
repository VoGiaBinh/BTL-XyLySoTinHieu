import torch
import matplotlib.pyplot as plt
import sys
import os

from models.fjepa_audio import FreqRobustClassifier
from utils.audio_transform import preprocess
from utils.dataset import ESC10_CLASSES

MODEL_PATH = "best_model.pth"


def predict(audio_path: str):
    """
    Phân loại 1 file âm thanh bất kỳ và hiển thị kết quả.

    Args:
        audio_path: Đường dẫn đến file .wav cần phân loại
    """
    if not os.path.exists(audio_path):
        print(f"[Lỗi] Không tìm thấy file: {audio_path}")
        return

    if not os.path.exists(MODEL_PATH):
        print(f"[Lỗi] Chưa có model! Hãy chạy train.py trước.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = FreqRobustClassifier(num_classes=10).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    # Tiền xử lý file âm thanh
    mel_tensor = preprocess(audio_path, augment=False)  # (1, 128, T)
    mel_input  = mel_tensor.unsqueeze(0).to(device)     # (1, 1, 128, T)

    # Dự đoán
    with torch.no_grad():
        logits      = model(mel_input)                  # (1, 10)
        probs       = torch.softmax(logits, dim=1)[0]   # (10,)
        pred_idx    = probs.argmax().item()
        confidence  = probs[pred_idx].item() * 100

    pred_class = ESC10_CLASSES[pred_idx]

    print(f"\n{'='*45}")
    print(f"  File    : {os.path.basename(audio_path)}")
    print(f"  Kết quả : {pred_class.upper()}")
    print(f"  Độ tin  : {confidence:.1f}%")
    print(f"{'='*45}")

    # Top-3 dự đoán
    top3 = probs.topk(3)
    print("\n  Top-3 dự đoán:")
    for i, (p, idx) in enumerate(zip(top3.values, top3.indices)):
        print(f"    {i+1}. {ESC10_CLASSES[idx.item()]:<20} {p.item()*100:.1f}%")

    # Vẽ Mel Spectrogram + biểu đồ xác suất
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    # Panel 1: Mel Spectrogram
    axes[0].imshow(mel_tensor[0].numpy(), aspect='auto',
                   origin='lower', cmap='magma')
    axes[0].set_title(f"Mel Spectrogram\n{os.path.basename(audio_path)}")
    axes[0].set_xlabel("Thời gian (frames)")
    axes[0].set_ylabel("Tần số Mel")

    # Panel 2: Xác suất từng lớp
    colors = ['#e74c3c' if i == pred_idx else '#3498db'
              for i in range(len(ESC10_CLASSES))]
    bars = axes[1].barh(ESC10_CLASSES, probs.cpu().numpy() * 100, color=colors)
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel("Xác suất (%)")
    axes[1].set_title(f"Kết quả: {pred_class.upper()} ({confidence:.1f}%)")

    # Thêm nhãn số lên từng bar
    for bar, prob in zip(bars, probs.cpu().numpy()):
        if prob > 0.02:
            axes[1].text(prob * 100 + 0.5, bar.get_y() + bar.get_height() / 2,
                        f"{prob*100:.1f}%", va='center', fontsize=8)

    plt.tight_layout()
    out_path = "inference_result.png"
    plt.savefig(out_path, dpi=150)
    print(f"\n  Đã lưu biểu đồ → {out_path}")
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Cách dùng: python inference.py <đường_dẫn_file.wav>")
        print("Ví dụ   : python inference.py test_audio.wav")
    else:
        predict(sys.argv[1])
