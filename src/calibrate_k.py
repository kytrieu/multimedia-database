"""
calibrate_k.py
Chọn hệ số K của độ mịn bề mặt (Mục 2.6.2): K = 1 / trung vị phương sai Laplacian,
để keyframe trung vị có độ mịn 0,5. Lấy mẫu mỗi lớp vài video.
Dùng:  python calibrate_k.py "D:/.../data" [--per-class 10]
Sau đó sửa SMOOTHNESS_K trong config.py rồi mới nạp CSDL.
"""
import argparse, os, random
from pathlib import Path
import cv2
import numpy as np
from keyframe_extractor import extract_keyframes_from_video

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--per-class", type=int, default=10)
args = ap.parse_args()

random.seed(42)
variances = []
for cls in sorted(d for d in os.listdir(args.dataset) if os.path.isdir(os.path.join(args.dataset, d))):
    folder = os.path.join(args.dataset, cls)
    files = [f for f in os.listdir(folder) if Path(f).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}]
    for f in random.sample(files, min(args.per_class, len(files))):
        _, _, kfs = extract_keyframes_from_video(os.path.join(folder, f))
        for _, frame in kfs:
            g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
            lap = cv2.Laplacian(g.astype(np.float32) / 255.0, cv2.CV_32F, ksize=1)
            variances.append(float(np.var(lap)))
    print(f"{cls}: tích lũy {len(variances)} keyframe")

med = float(np.median(variances))
print(f"\nTrung vị phương sai Laplacian = {med:.6f}")
print(f"=> Đề xuất SMOOTHNESS_K = {1.0 / med:.1f}   (đặt vào config.py)")
