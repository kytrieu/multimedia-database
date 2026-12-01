"""
keyframe_extractor.py
Nhiệm vụ: Nhận ĐẦU VÀO LÀ FILE VIDEO (.mp4, .avi, ...),
thực hiện phân đoạn và trích chọn tối đa 5 khung hình đại diện (Keyframes)
theo đúng giải thuật tại Mục 1.4 Báo cáo.
"""
import cv2
import numpy as np
import config

def crop_and_resize_frame(frame):
    """Cắt giữa ảnh về chuẩn tỉ lệ 16:9 và resize về 320x180 (Trang 16)"""
    h, w = frame.shape[:2]
    cur_ratio = w / h
    if cur_ratio > config.TARGET_ASPECT_RATIO:
        new_w = int(h * config.TARGET_ASPECT_RATIO)
        start_x = (w - new_w) // 2
        frame_crop = frame[:, start_x:start_x + new_w]
    else:
        new_h = int(w / config.TARGET_ASPECT_RATIO)
        start_y = (h - new_h) // 2
        frame_crop = frame[start_y:start_y + new_h, :]
    return cv2.resize(frame_crop, (config.FRAME_WIDTH, config.FRAME_HEIGHT))

def compute_hsv_27_hist(frame_320x180):
    """
    Tính lược đồ màu HSV 27 ô (mỗi kênh chia 3 khoảng) để phân đoạn (Mục 1.4.2)
    H: 3 khoảng [0, 60), [60, 120), [120, 180)
    S: 3 khoảng [0, 85), [85, 170), [170, 256)
    V: 3 khoảng [0, 85), [85, 170), [170, 256)
    """
    hsv = cv2.cvtColor(frame_320x180, cv2.COLOR_BGR2HSV)
    h_bin = np.clip(hsv[:, :, 0] // 60, 0, 2).astype(int)
    s_bin = np.clip(hsv[:, :, 1] // 85, 0, 2).astype(int)
    v_bin = np.clip(hsv[:, :, 2] // 85, 0, 2).astype(int)
    bin_27 = h_bin * 9 + s_bin * 3 + v_bin
    return np.bincount(bin_27.ravel(), minlength=27) / float(config.TOTAL_PIXELS)

def extract_keyframes_from_video(video_path):
    """
    ĐẦU VÀO: Đường dẫn tệp video
    ĐẦU RA: duration (float), fps (float), danh sách [(timestamp_sec, frame_bgr_320x180)]
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Không thể mở file video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0.0

    # 1. Thu thập các khung hình ứng viên mỗi 1s từ giây 0.5 (Mục 1.4.3)
    candidates = []
    t = config.SAMPLE_START_SEC
    while t < duration:
        frame_idx = int(t * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret:
            frame_norm = crop_and_resize_frame(frame)
            candidates.append((t, frame_norm))
        t += config.SAMPLE_INTERVAL_SEC

    # Dự phòng (Mục 1.4.3a): video quá ngắn / không lấy được khung nào
    # thì dùng khung hình đầu tiên làm khung hình ứng viên duy nhất.
    if not candidates:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
        if ret:
            candidates.append((0.0, crop_and_resize_frame(frame)))

    cap.release()

    if not candidates:
        return duration, fps, []

    # 2. Thuật toán chọn khung hình mốc M và kiểm tra vượt ngưỡng tau (Mục 1.4.3.b)
    # Khởi tạo khung hình đầu tiên làm keyframe đầu tiên và làm mốc M
    keyframes = [candidates[0]]
    M_hist = compute_hsv_27_hist(candidates[0][1])

    for t_cand, frame_cand in candidates[1:]:
        if len(keyframes) >= config.MAX_KEYFRAMES_PER_VIDEO:
            break
        cand_hist = compute_hsv_27_hist(frame_cand)
        # Độ sai khác giao thoa: d(Ft, M) = 1 - sum(min(Hi(Ft), Hi(M)))
        d = 1.0 - np.sum(np.minimum(cand_hist, M_hist))
        if d >= config.KEYFRAME_DIFF_THRESHOLD:
            keyframes.append((t_cand, frame_cand))
            M_hist = cand_hist  # Cập nhật khung hình mốc mới

    return duration, fps, keyframes
