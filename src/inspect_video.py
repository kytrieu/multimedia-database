"""
inspect_video.py
Kiểm tra riêng 1 video:
  1. Thuật toán chọn keyframe (Mục 1.4) lấy những khung nào, vì sao chọn / bỏ.
  2. Mỗi keyframe có đủ 131 đặc trưng (35 + 17 + 13 + 66) hay không.
  3. In vector 131 giá trị kèm tên từng đặc trưng; lưu ảnh keyframe và file CSV.

Đặt file này cùng thư mục với config.py, keyframe_extractor.py, feature_extractor.py.

Cách dùng:
    python inspect_video.py "D:/.../autumn_01.mp4"
    python inspect_video.py video.mp4 --kf 2        # in vector 131 của keyframe số 2
    python inspect_video.py video.mp4 --all         # in vector 131 của mọi keyframe
    python inspect_video.py video.mp4 --out ket_qua # thư mục lưu ảnh và CSV
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

import config
from keyframe_extractor import (crop_and_resize_frame, compute_hsv_27_hist,
                                extract_keyframes_from_video)
from feature_extractor import extract_131_features


# --------------------------------------------------------------------------
# Tên 131 đặc trưng theo đúng thứ tự trong feature_extractor.py (Mục 2.7)
# --------------------------------------------------------------------------
def build_feature_names():
    color = ([f"hsv_o{i:02d}" + ("(tối)" if i == 0 else "(xám)" if i == 1
                                  else "(sáng nhạt)" if i == 2 else "")
              for i in range(27)]
             + ["ti_le_do", "ti_le_cam", "ti_le_vang", "ti_le_luc", "ti_le_lam"]
             + ["mau_tb_a", "mau_tb_b", "bao_hoa_tb_S"])
    light = (["do_sang_tb", "tuong_phan_std", "tuong_phan_dai_dong",
              "chói_dien_tich", "chói_tam_ngang", "chói_tam_doc",
              "chói_do_tron", "chói_quang_sang"]
             + [f"luoi3x3_o{i}" for i in range(1, 10)])
    layout = (["chan_troi_vi_tri", "chan_troi_do_ro", "ti_le_bau_troi",
               "vien_troi_go_ghe", "vien_troi_bac_nhay"]
              + [f"huong_canh_{k}" for k in range(8)])
    texture = (["mat_do_canh", "do_sac_canh", "do_min_be_mat", "do_hon_loan_xam"]
               + [f"lbp_{j:02d}" for j in range(59)]
               + ["glcm_tuong_phan", "glcm_dong_nhat", "glcm_nang_luong"])
    return color, light, layout, texture


def hr(char="=", n=96):
    print(char * n)


# --------------------------------------------------------------------------
# Phần 1: mô phỏng từng bước chọn keyframe và in nhật ký
# --------------------------------------------------------------------------
def trace_keyframe_selection(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Không thể mở file video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    hr()
    print("THÔNG TIN VIDEO")
    hr()
    print(f"  Tệp            : {video_path}")
    print(f"  Kích thước gốc : {w}x{h}  ->  chuẩn hóa {config.FRAME_WIDTH}x{config.FRAME_HEIGHT}")
    print(f"  FPS            : {fps:.2f}")
    print(f"  Tổng số khung  : {total_frames}")
    print(f"  Thời lượng     : {duration:.2f} giây")
    print(f"  Tham số        : bắt đầu {config.SAMPLE_START_SEC}s, bước {config.SAMPLE_INTERVAL_SEC}s, "
          f"ngưỡng tau = {config.KEYFRAME_DIFF_THRESHOLD}, tối đa {config.MAX_KEYFRAMES_PER_VIDEO} keyframe")

    # Thu thập khung ứng viên (giống extract_keyframes_from_video)
    candidates = []
    t = config.SAMPLE_START_SEC
    while t < duration:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ret, frame = cap.read()
        if ret:
            candidates.append((t, int(t * fps), crop_and_resize_frame(frame)))
        t += config.SAMPLE_INTERVAL_SEC

    fallback = False
    if not candidates:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
        if ret:
            candidates.append((0.0, 0, crop_and_resize_frame(frame)))
            fallback = True
    cap.release()

    print(f"\n  Số khung ứng viên: {len(candidates)}"
          + ("  (video quá ngắn: dùng khung đầu tiên làm dự phòng)" if fallback else ""))

    hr()
    print("NHẬT KÝ CHỌN KEYFRAME  (d = 1 - tổng min(H_ứng viên, H_mốc); chọn khi d >= tau)")
    hr()
    print(f"{'Mốc t (s)':>10} {'Chỉ số khung':>13} {'d so với mốc M':>16}   Quyết định")
    print("-" * 96)

    if not candidates:
        print("  Không đọc được khung hình nào.")
        return duration, fps, []

    selected = [candidates[0]]
    M_t = candidates[0][0]
    M_hist = compute_hsv_27_hist(candidates[0][2])
    print(f"{candidates[0][0]:>10.2f} {candidates[0][1]:>13d} {'-':>16}   CHỌN (khung đầu tiên, làm mốc M)")

    stopped = False
    for t_c, idx_c, frame_c in candidates[1:]:
        if len(selected) >= config.MAX_KEYFRAMES_PER_VIDEO:
            if not stopped:
                print(f"{t_c:>10.2f} {idx_c:>13d} {'':>16}   DỪNG: đã đủ {config.MAX_KEYFRAMES_PER_VIDEO} keyframe,"
                      f" bỏ qua các khung còn lại")
                stopped = True
            continue
        cand_hist = compute_hsv_27_hist(frame_c)
        d = 1.0 - float(np.sum(np.minimum(cand_hist, M_hist)))
        if d >= config.KEYFRAME_DIFF_THRESHOLD:
            selected.append((t_c, idx_c, frame_c))
            print(f"{t_c:>10.2f} {idx_c:>13d} {d:>16.4f}   CHỌN (d >= {config.KEYFRAME_DIFF_THRESHOLD}, "
                  f"mốc M mới = {t_c:.2f}s)")
            M_hist = cand_hist
            M_t = t_c
        else:
            print(f"{t_c:>10.2f} {idx_c:>13d} {d:>16.4f}   bỏ (d < {config.KEYFRAME_DIFF_THRESHOLD}, "
                  f"vẫn so với mốc {M_t:.2f}s)")

    print("-" * 96)
    print(f"  => Keyframe được chọn: {len(selected)}  tại các giây: "
          f"{[round(s[0], 2) for s in selected]}")

    # Đối chiếu với hàm thật đang dùng khi nạp CSDL
    _, _, real = extract_keyframes_from_video(video_path)
    same = [round(r[0], 2) for r in real] == [round(s[0], 2) for s in selected]
    print(f"  => Đối chiếu với extract_keyframes_from_video(): {'KHỚP' if same else 'KHÔNG KHỚP'}")
    return duration, fps, real


# --------------------------------------------------------------------------
# Phần 2: trích 131 đặc trưng và kiểm tra
# --------------------------------------------------------------------------
def inspect_features(keyframes, names, kf_to_print, print_all, out_dir, video_stem):
    color_n, light_n, layout_n, texture_n = names
    all_names = color_n + light_n + layout_n + texture_n
    assert len(all_names) == 131, "Danh sách tên đặc trưng không đủ 131"

    os.makedirs(out_dir, exist_ok=True)
    rows = []

    hr()
    print("KIỂM TRA SỐ CHIỀU ĐẶC TRƯNG TỪNG KEYFRAME")
    hr()
    print(f"{'KF':>3} {'t (s)':>7} | {'màu':>4} {'sáng':>5} {'bố cục':>7} {'bề mặt':>7} | "
          f"{'gộp':>4} | {'= 35+17+13+66':>14} | {'gộp == nối 4 bộ':>16} | NaN/Inf")
    print("-" * 96)

    vectors = []
    all_ok = True
    for i, (t, frame) in enumerate(keyframes, start=1):
        img_path = os.path.join(out_dir, f"{video_stem}_kf{i}_t{t:.1f}s.jpg")
        cv2.imwrite(img_path, frame)

        c, l, lay, tex, comb = extract_131_features(frame)
        dims_ok = (len(c), len(l), len(lay), len(tex), len(comb)) == (35, 17, 13, 66, 131)
        concat_ok = np.allclose(np.concatenate([c, l, lay, tex]), comb)
        finite_ok = bool(np.all(np.isfinite(comb)))
        all_ok &= dims_ok and concat_ok and finite_ok

        print(f"{i:>3} {t:>7.2f} | {len(c):>4} {len(l):>5} {len(lay):>7} {len(tex):>7} | "
              f"{len(comb):>4} | {'đúng' if dims_ok else 'SAI':>14} | "
              f"{'đúng' if concat_ok else 'SAI':>16} | {'không có' if finite_ok else 'CÓ LỖI'}")
        vectors.append((t, comb, c, l, lay, tex))
        rows.append([f"kf{i}", f"{t:.2f}"] + [f"{v:.6f}" for v in comb])

    print("-" * 96)
    print(f"  => Kết luận: {'TẤT CẢ keyframe đều đủ 131 đặc trưng, hợp lệ.' if all_ok else 'CÓ LỖI, xem bảng trên.'}")

    # Lưu CSV
    csv_path = os.path.join(out_dir, f"{video_stem}_features131.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["keyframe", "timestamp"] + all_names)
        wr.writerows(rows)

    # In vector 131 giá trị
    targets = range(1, len(vectors) + 1) if print_all else [kf_to_print]
    for k in targets:
        if not (1 <= k <= len(vectors)):
            print(f"\n[-] Không có keyframe số {k} (video có {len(vectors)} keyframe).")
            continue
        t, comb, c, l, lay, tex = vectors[k - 1]
        print()
        hr()
        print(f"VECTOR 131 ĐẶC TRƯNG CỦA KEYFRAME {k}  (t = {t:.2f}s)")
        hr()
        groups = [("BỘ MÀU (35)", color_n, c), ("BỘ ÁNH SÁNG (17)", light_n, l),
                  ("BỘ BỐ CỤC (13)", layout_n, lay), ("BỘ BỀ MẶT (66)", texture_n, tex)]
        pos = 0
        for title, nm, vec in groups:
            print(f"\n--- {title}  |  tổng = {vec.sum():.4f}, min = {vec.min():.4f}, max = {vec.max():.4f} ---")
            for name, val in zip(nm, vec):
                print(f"  [{pos:>3}] {name:<22} {val: .6f}")
                pos += 1
        print("\nVector gộp dạng mảng (131 số):")
        np.set_printoptions(precision=4, suppress=True, linewidth=110)
        print(comb)

    print(f"\n[+] Đã lưu ảnh keyframe và CSV vào: {os.path.abspath(out_dir)}")
    print(f"    CSV: {csv_path}")


def main():
    ap = argparse.ArgumentParser(description="Kiểm tra keyframe và 131 đặc trưng của 1 video")
    ap.add_argument("video", help="đường dẫn file video")
    ap.add_argument("--kf", type=int, default=1, help="keyframe cần in vector 131 (mặc định 1)")
    ap.add_argument("--all", action="store_true", help="in vector 131 của tất cả keyframe")
    ap.add_argument("--out", default="inspect_output", help="thư mục lưu ảnh và CSV")
    args = ap.parse_args()

    if not os.path.isfile(args.video):
        print(f"[-] File không tồn tại: {args.video}")
        sys.exit(1)

    _, _, keyframes = trace_keyframe_selection(args.video)
    if not keyframes:
        print("[-] Không có keyframe nào để trích đặc trưng.")
        sys.exit(1)

    print()
    stem = os.path.splitext(os.path.basename(args.video))[0]
    inspect_features(keyframes, build_feature_names(), args.kf, args.all, args.out, stem)


if __name__ == "__main__":
    main()
