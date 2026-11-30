"""
search_engine.py
Nhiệm vụ: Thực hiện yêu cầu Mục 4 của Đề bài: đầu vào là 1 ảnh, đầu ra là 5 video
giống nhất, xếp giảm dần theo độ tương đồng.

CÔNG THỨC SO KHỚP
-----------------
1. Chuẩn hóa từng chiều: hiệu giữa hai vector được chia cho độ lệch chuẩn của chiều
   đó trên toàn CSDL (sigma_i, có sàn config.STD_FLOOR), để các chiều khác thang đo
   (lược đồ tổng bằng 1, lưới 3x3 trong [-1,1], ...) đóng góp cân bằng.
2. Khoảng cách trung bình bình phương gốc (RMS) trên các chiều "đang hoạt động":
       d(q, k) = sqrt( sum_i m_i * ((q_i - k_i)/sigma_i)^2 / sum_i m_i )
   m_i = 1 nếu chiều i được so khớp, 0 nếu bị bỏ qua (xem quy tắc bên dưới).
3. Độ tương đồng: sim = 1 / (1 + d).
4. Chế độ "weighted" (mặc định): sim = sum_b w_b * sim_b trên 4 bộ con
   (màu 0.35, sáng 0.20, bố cục 0.25, bề mặt 0.20). Chế độ "combined": một phép
   tính duy nhất trên bộ gộp 131 chiều.
5. Độ tương đồng video: S(Q, V) = max trên các keyframe của V (Mục 1.5).

QUY TẮC BỎ QUA CHIỀU (m_i = 0), theo Báo cáo
--------------------------------------------
- Vùng sáng mạnh (Mục 2.4.4): tâm ngang, tâm dọc chỉ được so khi CẢ HAI khung đều
  có vùng chói (diện tích > 0). Ngược lại giá trị 0.5 mặc định bị bỏ qua.
- Biểu đồ hướng cạnh (Mục 2.5.3): nếu CẢ HAI khung đều là cảnh gần phẳng (8 cột đều
  bằng 1/8) thì 8 chiều này bị bỏ qua vì so khớp không có ý nghĩa.
"""
import cv2
import numpy as np
import config
from keyframe_extractor import crop_and_resize_frame, extract_keyframes_from_video
from feature_extractor import extract_131_features
from database_manager import MongoDatabaseManager

# Chỉ số trong các vector con
_GLARE_AREA, _GLARE_CX, _GLARE_CY = 3, 4, 5      # trong bộ ánh sáng (17D)
_EDGE_HIST = slice(5, 13)                        # trong bộ bố cục (13D)
_FLAT_VALUE = 1.0 / 8.0
_FLAT_TOL = 1e-6


def _prepare_db(all_kf):
    """Xếp các vector của CSDL thành ma trận và tính độ lệch chuẩn từng chiều."""
    C = np.stack([r['vector_color'] for r in all_kf])
    L = np.stack([r['vector_light'] for r in all_kf])
    Y = np.stack([r['vector_layout'] for r in all_kf])
    T = np.stack([r['vector_texture'] for r in all_kf])

    def sd(M):
        return np.maximum(M.std(axis=0), config.STD_FLOOR)

    return {'C': C, 'L': L, 'Y': Y, 'T': T,
            'sd_C': sd(C), 'sd_L': sd(L), 'sd_Y': sd(Y), 'sd_T': sd(T)}


def _build_masks(q_light, q_layout, L, Y):
    """Mặt nạ chiều hoạt động cho bộ ánh sáng và bộ bố cục (xem quy tắc ở đầu file)."""
    a_light = np.ones(L.shape, dtype=np.float32)
    both_glare = (q_light[_GLARE_AREA] > 0) & (L[:, _GLARE_AREA] > 0)
    a_light[:, _GLARE_CX] = both_glare
    a_light[:, _GLARE_CY] = both_glare

    a_layout = np.ones(Y.shape, dtype=np.float32)
    q_flat = bool(np.all(np.abs(q_layout[_EDGE_HIST] - _FLAT_VALUE) < _FLAT_TOL))
    db_flat = np.all(np.abs(Y[:, _EDGE_HIST] - _FLAT_VALUE) < _FLAT_TOL, axis=1)
    both_flat = np.logical_and(q_flat, db_flat)
    a_layout[:, _EDGE_HIST] = (~both_flat)[:, None]
    return a_light, a_layout


def _masked_sim(q, M, sd, active):
    """sim = 1/(1+d), d = RMS của hiệu đã chuẩn hóa trên các chiều hoạt động."""
    z2 = ((M - q) / sd) ** 2
    cnt = np.maximum(active.sum(axis=1), 1.0)
    d = np.sqrt((z2 * active).sum(axis=1) / cnt)
    return 1.0 / (1.0 + d)


def _similarity_vector(q_feat, P, use_weighted):
    """Độ tương đồng giữa 1 khung truy vấn và TOÀN BỘ keyframe CSDL (mảng N phần tử)."""
    qc, ql, qy, qt, _ = q_feat
    a_light, a_layout = _build_masks(ql, qy, P['L'], P['Y'])
    ones_c = np.ones(P['C'].shape, dtype=np.float32)
    ones_t = np.ones(P['T'].shape, dtype=np.float32)

    if use_weighted:
        return (config.WEIGHT_COLOR * _masked_sim(qc, P['C'], P['sd_C'], ones_c) +
                config.WEIGHT_LIGHT * _masked_sim(ql, P['L'], P['sd_L'], a_light) +
                config.WEIGHT_LAYOUT * _masked_sim(qy, P['Y'], P['sd_Y'], a_layout) +
                config.WEIGHT_TEXTURE * _masked_sim(qt, P['T'], P['sd_T'], ones_t))

    # Chế độ bộ gộp 131 chiều: thứ tự màu, sáng, bố cục, bề mặt
    X = np.hstack([P['C'], P['L'], P['Y'], P['T']])
    sd_X = np.concatenate([P['sd_C'], P['sd_L'], P['sd_Y'], P['sd_T']])
    q_comb = np.concatenate([qc, ql, qy, qt])
    active = np.hstack([ones_c, a_light, a_layout, ones_t])
    return _masked_sim(q_comb, X, sd_X, active)


def _rank_videos(sims, all_kf, top_k):
    """S(Q, V) = max độ tương đồng trên các keyframe của video; sắp giảm dần, lấy Top K."""
    best = {}
    for i, item in enumerate(all_kf):
        s = float(sims[i])
        vid = item['video_id']
        if vid not in best or s > best[vid]['similarity']:
            best[vid] = {
                'video_id': vid,
                'file_name': item['file_name'],
                'video_path': item['video_path'],
                'class_label': item['class_label'],
                'best_keyframe_path': item['keyframe_path'],
                'best_keyframe_time': item['timestamp'],
                'similarity': s
            }
    ranked = sorted(best.values(), key=lambda x: x['similarity'], reverse=True)
    return ranked[:top_k]


def search_top_5_by_image(query_image_path, db_manager=None, top_k=5, use_weighted=True):
    """
    TÌM KIẾM THEO ĐỀ BÀI MỤC 4.
    Đầu vào: 1 file ảnh. Đầu ra: top_k video giống nhất, giảm dần theo độ tương đồng.
    use_weighted: True = trọng số 4 bộ con, False = bộ gộp 131 chiều.
    """
    should_close = False
    if db_manager is None:
        db_manager = MongoDatabaseManager()
        should_close = True

    img_bgr = cv2.imread(query_image_path)
    if img_bgr is None:
        if should_close:
            db_manager.close()
        raise ValueError(f"Không thể đọc file ảnh: {query_image_path}")
    img_norm = crop_and_resize_frame(img_bgr)
    q_feat = extract_131_features(img_norm)

    all_kf = db_manager.load_all_keyframe_features()
    if not all_kf:
        print("[-] CSDL MongoDB hiện chưa có dữ liệu! Vui lòng nạp video trước.")
        if should_close:
            db_manager.close()
        return []

    P = _prepare_db(all_kf)
    sims = _similarity_vector(q_feat, P, use_weighted)
    results = _rank_videos(sims, all_kf, top_k)

    if should_close:
        db_manager.close()
    return results


def search_top_5_by_video(query_video_path, db_manager=None, top_k=5, use_weighted=True):
    """
    TÍNH NĂNG MỞ RỘNG: đầu vào là 1 file video.
    Với mỗi keyframe CSDL lấy độ tương đồng lớn nhất trên các keyframe truy vấn.
    """
    should_close = False
    if db_manager is None:
        db_manager = MongoDatabaseManager()
        should_close = True

    _, _, q_keyframes = extract_keyframes_from_video(query_video_path)
    if not q_keyframes:
        print("[-] Video truy vấn không trích xuất được keyframe!")
        if should_close:
            db_manager.close()
        return []

    q_features = [extract_131_features(kf[1]) for kf in q_keyframes]

    all_kf = db_manager.load_all_keyframe_features()
    if not all_kf:
        if should_close:
            db_manager.close()
        return []

    P = _prepare_db(all_kf)
    sims = np.maximum.reduce([_similarity_vector(qf, P, use_weighted) for qf in q_features])
    results = _rank_videos(sims, all_kf, top_k)

    if should_close:
        db_manager.close()
    return results