import os
import glob
import numpy as np
import librosa
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, accuracy_score,
    precision_recall_fscore_support, classification_report,
)

# ----------------------------------------------------------------------
# 0. CẤU HÌNH
# ----------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ESC10_ROOT = os.path.join(SCRIPT_DIR, "dataset", "ESC-50")  # <-- thư mục gốc ESC-50 (chứa audio/ và meta/)
AUDIO_DIR = os.path.join(ESC10_ROOT, "audio")
META_CSV = os.path.join(ESC10_ROOT, "meta", "esc50.csv")
SR = 22050                          # Tần số lấy mẫu chuẩn hoá
FILTER_ORDER = 4                    # Bậc bộ lọc Butterworth
ENERGY_BAND_FRACTION = 0.70         # % năng lượng dùng để xác định dải tần đặc trưng
TEST_SIZE = 0.2
RANDOM_STATE = 42

CLASSES = [
    "dog", "rooster", "rain", "sea_waves", "crackling_fire",
    "crickets", "chirping_birds", "water_drops", "wind", "thunderstorm",
]


# ----------------------------------------------------------------------
# 1. NẠP DỮ LIỆU
# ----------------------------------------------------------------------
def load_dataset(audio_dir=AUDIO_DIR, meta_csv=META_CSV):
    """
    Đọc cấu trúc ESC-50 chuẩn:
        ESC10_ROOT/audio/<filename>.wav      (tất cả file dồn vào 1 thư mục)
        ESC10_ROOT/meta/esc50.csv            (cột 'filename' và 'category')
    Chỉ giữ lại các dòng có category nằm trong CLASSES (10 lớp đang dùng).
    """
    import csv

    if not os.path.isfile(meta_csv):
        raise FileNotFoundError(
            f"Không tìm thấy file metadata '{meta_csv}'. "
            f"Hãy kiểm tra lại ESC10_ROOT (đang trỏ tới '{ESC10_ROOT}')."
        )
    if not os.path.isdir(audio_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục audio '{audio_dir}'.")

    files, labels = [], []
    missing_audio = 0
    with open(meta_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            category = row["category"].strip()
            if category not in CLASSES:
                continue
            fpath = os.path.join(audio_dir, row["filename"])
            if not os.path.isfile(fpath):
                missing_audio += 1
                continue
            files.append(fpath)
            labels.append(category)

    if missing_audio:
        print(f"[CẢNH BÁO] {missing_audio} file được liệt kê trong CSV nhưng không tồn tại trong '{audio_dir}'.")

    counts = {cls: labels.count(cls) for cls in CLASSES}
    print("Số mẫu mỗi lớp tìm được:")
    for cls in CLASSES:
        flag = "" if counts[cls] > 0 else "  [CẢNH BÁO: 0 mẫu]"
        print(f"  {cls:16s}: {counts[cls]:3d}{flag}")

    return files, labels


# ----------------------------------------------------------------------
# 2. XÁC ĐỊNH DẢI TẦN ĐẶC TRƯNG CHO MỖI LỚP (từ tập TRAIN)
# ----------------------------------------------------------------------
def average_spectrum(file_list, sr=SR, n_fft=2048):
    """Phổ biên độ trung bình (sau FFT) trên toàn bộ file của một lớp."""
    acc = None
    for f in file_list:
        x, _ = librosa.load(f, sr=sr, mono=True)
        spec = np.abs(np.fft.rfft(x, n=n_fft))
        acc = spec if acc is None else acc + spec[: len(acc)] if len(spec) >= len(acc) else acc[: len(spec)] + spec
    return acc / len(file_list)


# ----------------------------------------------------------------------
# 2. DÀN LỌC CỐ ĐỊNH (FILTER BANK) DÙNG CHUNG CHO MỌI LỚP
# ----------------------------------------------------------------------
# Thay vì mỗi lớp chỉ dùng 1 băng tần riêng (dễ bị trùng băng giữa các lớp
# có phổ tập trung gần nhau, như rain/wind/thunderstorm cùng ở dải thấp),
# ta dùng MỘT dàn lọc cố định N_BANDS băng trải đều theo thang log trên
# toàn dải tần, áp dụng giống nhau cho mọi mẫu. Mỗi mẫu khi đó được biểu
# diễn bằng một VECTOR năng lượng N_BANDS chiều — đây vẫn hoàn toàn là một
# phép biến đổi LTI tuyến tính (không có tham số học bằng gradient), chỉ
# khác là dùng nhiều bộ lọc thay vì một bộ lọc duy nhất để tăng khả năng
# phân biệt giữa các lớp âm thanh có phổ chồng lấn.
N_BANDS = 12
FBANK_LOW = 30.0     # Hz
FBANK_HIGH = SR / 2 - 100  # gần Nyquist


def build_filterbank(n_bands=N_BANDS, f_low=FBANK_LOW, f_high=FBANK_HIGH, sr=SR, order=FILTER_ORDER):
    """Tạo n_bands bộ lọc Butterworth bandpass, biên tần số cách đều theo thang log."""
    edges = np.geomspace(f_low, f_high, n_bands + 1)
    sos_list = []
    for i in range(n_bands):
        lo, hi = edges[i], edges[i + 1]
        sos = design_bandpass(lo, hi, sr=sr, order=order)
        sos_list.append(sos)
    return sos_list, edges


def design_bandpass(f_low, f_high, sr=SR, order=FILTER_ORDER):
    """Thiết kế bộ lọc Butterworth bandpass dạng SOS (ổn định số học tốt hơn dạng b,a)."""
    nyq = sr / 2.0
    low = max(f_low / nyq, 1e-4)
    high = min(f_high / nyq, 0.999)
    if high <= low:
        high = low + 1e-3
    sos = butter(order, [low, high], btype="bandpass", output="sos")
    return sos


def relative_energy_ratio(x, sos):
    x = x.astype(np.float64, copy=False)  # tránh tràn số khi bình phương (float32 dễ overflow)
    y = sosfiltfilt(sos, x)
    e_band = np.sum(y ** 2)
    e_total = np.sum(x ** 2) + 1e-9
    ratio = e_band / e_total
    if not np.isfinite(ratio):
        ratio = 0.0
    return ratio


def extract_band_features(x, filterbank):
    """Vector đặc trưng N_BANDS chiều: tỷ lệ năng lượng tương đối tại mỗi băng."""
    feats = np.array([relative_energy_ratio(x, sos) for sos in filterbank], dtype=np.float64)
    norm = np.linalg.norm(feats)
    if norm > 1e-9:
        feats = feats / norm  # chuẩn hoá vector đơn vị: so sánh HÌNH DẠNG phổ, không phụ thuộc mức năng lượng tổng
    return feats


# ----------------------------------------------------------------------
# 3. HỌC TÂM LỚP (CLASS CENTROID) TỪ TẬP TRAIN
# ----------------------------------------------------------------------
def build_class_centroids(train_files, train_labels, filterbank):
    centroids = {}
    print("  Đang trích đặc trưng filter-bank cho tập train để tính tâm lớp...")
    feats_by_class = {cls: [] for cls in CLASSES}
    for f, label in zip(train_files, train_labels):
        x, _ = librosa.load(f, sr=SR, mono=True)
        feats_by_class[label].append(extract_band_features(x, filterbank))
    for cls in CLASSES:
        if feats_by_class[cls]:
            centroids[cls] = np.mean(feats_by_class[cls], axis=0)
        else:
            centroids[cls] = np.zeros(len(filterbank))
        print(f"  Lớp '{cls:16s}': tâm lớp = {np.round(centroids[cls], 3)}")
    return centroids


# ----------------------------------------------------------------------
# 4. SUY LUẬN: CHỌN LỚP CÓ TÂM GẦN NHẤT (KHOẢNG CÁCH EUCLID)
# ----------------------------------------------------------------------
def predict_lti(file_path, filterbank, centroids, sr=SR):
    x, _ = librosa.load(file_path, sr=sr, mono=True)
    feats = extract_band_features(x, filterbank)
    dists = {cls: np.linalg.norm(feats - c) for cls, c in centroids.items()}
    pred_cls = min(dists, key=dists.get)  # khoảng cách càng nhỏ càng giống
    return pred_cls, dists


# ----------------------------------------------------------------------
# 5. MAIN
# ----------------------------------------------------------------------
def main():
    print("Đang nạp danh sách file...")
    files, labels = load_dataset()
    print(f"Tổng số mẫu: {len(files)}")

    train_files, test_files, train_labels, test_labels = train_test_split(
        files, labels, test_size=TEST_SIZE, stratify=labels, random_state=RANDOM_STATE
    )
    print(f"Train: {len(train_files)} mẫu | Test: {len(test_files)} mẫu")

    print("\nĐang thiết kế dàn lọc Butterworth cố định (filter bank)...")
    filterbank, edges = build_filterbank()
    print(f"  {N_BANDS} băng tần, biên (Hz): {np.round(edges, 1)}")

    print("\nĐang tính tâm lớp (centroid) từ tập train...")
    centroids = build_class_centroids(train_files, train_labels, filterbank)

    print("\nĐang suy luận trên tập test (nearest-centroid)...")
    y_true, y_pred = [], []
    for f, true_label in zip(test_files, test_labels):
        pred_label, _ = predict_lti(f, filterbank, centroids)
        y_true.append(true_label)
        y_pred.append(pred_label)

    # ---- Các chỉ số đánh giá ----
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)

    print("\n================ KẾT QUẢ BASELINE LTI (THẬT) ================")
    print(f"Accuracy tổng thể: {acc * 100:.2f}%")
    print("\nChi tiết theo lớp:")
    print(f"{'Lớp':16s} {'Precision':>10s} {'Recall':>10s} {'F1-score':>10s} {'Support':>8s}")
    for i, cls in enumerate(CLASSES):
        print(f"{cls:16s} {precision[i]:10.3f} {recall[i]:10.3f} {f1[i]:10.3f} {support[i]:8d}")
    print(f"\nF1-macro: {f1.mean():.3f}")

    print("\nMa trận nhầm lẫn (hàng = thật, cột = dự đoán):")
    print("           " + " ".join(f"{c[:6]:>7s}" for c in CLASSES))
    for i, row in enumerate(cm):
        print(f"{CLASSES[i][:10]:10s} " + " ".join(f"{v:7d}" for v in row))

    print("\nBáo cáo đầy đủ (sklearn):")
    print(classification_report(y_true, y_pred, labels=CLASSES, zero_division=0))

    # ---- Lưu kết quả ra file để dán vào báo cáo ----
    os.makedirs("results", exist_ok=True)
    np.savetxt("results/lti_confusion_matrix.csv", cm, fmt="%d", delimiter=",",
               header=",".join(CLASSES), comments="")
    with open("results/lti_summary.txt", "w", encoding="utf-8") as fout:
        fout.write(f"Accuracy: {acc*100:.2f}%\n")
        fout.write(f"F1-macro: {f1.mean():.3f}\n")
        for i, cls in enumerate(CLASSES):
            fout.write(f"{cls}: P={precision[i]:.3f} R={recall[i]:.3f} F1={f1[i]:.3f}\n")
        fout.write(f"\nDàn lọc filter-bank ({N_BANDS} băng, Hz):\n")
        fout.write(str(np.round(edges, 1).tolist()) + "\n")
        fout.write("\nTâm lớp (vector năng lượng đã chuẩn hoá theo từng băng):\n")
        for cls, c in centroids.items():
            fout.write(f"  {cls}: {np.round(c, 3).tolist()}\n")
    print("\nĐã lưu kết quả vào results/lti_confusion_matrix.csv và results/lti_summary.txt")


if __name__ == "__main__":
    main()