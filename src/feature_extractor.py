"""
feature_extractor.py
Nhiệm vụ: Nhận ĐẦU VÀO LÀ 1 KHUNG HÌNH (320x180 BGR uint8),
trích xuất chính xác 131 đặc trưng theo đúng định nghĩa tại Chương 2 Báo cáo Nhóm 11.
"""
import cv2
import numpy as np
import skimage.feature
import config

def extract_131_features(khung_mau):
    """
    Trích xuất toàn bộ 131 đặc trưng của khung hình.
    Trả về:
        vec_color: 35 giá trị (Bộ màu - Mục 2.7.1)
        vec_light: 17 giá trị (Bộ ánh sáng - Mục 2.7.2)
        vec_layout: 13 giá trị (Bộ bố cục - Mục 2.7.3)
        vec_texture: 66 giá trị (Bộ bề mặt - Mục 2.7.4)
        vec_combined: 131 giá trị (Bộ gộp - Mục 2.7.5)
    """
    N = config.TOTAL_PIXELS  # 57600

    # Tiền xử lý các ảnh dẫn xuất (Bảng Trang 16)
    anh_xam = cv2.cvtColor(khung_mau, cv2.COLOR_BGR2GRAY)
    anh_xam_mo_3x3 = cv2.GaussianBlur(anh_xam, (3, 3), 0)
    anh_xam_mo_5x5 = cv2.GaussianBlur(anh_xam, (5, 5), 0)
    anh_hsv = cv2.cvtColor(khung_mau, cv2.COLOR_BGR2HSV)
    anh_lab = cv2.cvtColor(khung_mau.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)

    H = anh_hsv[:, :, 0].astype(np.float32)
    S = anh_hsv[:, :, 1].astype(np.float32)
    V = anh_hsv[:, :, 2].astype(np.float32)
    Hd = H * 2.0  # Chuyển sắc độ sang dải [0, 360) độ

    # =========================================================================
    # 1. NHÓM MÀU SẮC (35 giá trị - Mục 2.2)
    # =========================================================================
    # 1.1 Lược đồ màu HSV 27 ô (dịch 15 độ, Trang 20)
    jH = np.floor(((Hd + 15.0) % 360.0) / 30.0).astype(int)
    jS = np.where(S >= 130, 1, 0)
    
    col_idx = np.zeros((180, 320), dtype=int)
    mask_dark = (V < 50)
    mask_gray = (~mask_dark) & (S < 40) & (V < 160)
    mask_light = (~mask_dark) & (S < 40) & (V >= 160)
    mask_color = (~mask_dark) & (S >= 40)
    
    col_idx[mask_dark] = 0
    col_idx[mask_gray] = 1
    col_idx[mask_light] = 2
    col_idx[mask_color] = 3 + 2 * jH[mask_color] + jS[mask_color]
    hsv_hist_27 = np.bincount(col_idx.ravel(), minlength=27) / float(N)

    # 1.2 Tỉ lệ năm nhóm màu (5 giá trị - Trang 21)
    color_valid = (S >= 40) & (V >= 50)
    red_m = color_valid & ((Hd >= 345) | (Hd < 15))
    orange_m = color_valid & (Hd >= 15) & (Hd < 45)
    yellow_m = color_valid & (Hd >= 45) & (Hd < 70)
    green_m = color_valid & (Hd >= 70) & (Hd < 170)
    blue_m = color_valid & (Hd >= 170) & (Hd < 260)
    color_ratio_5 = np.array([
        np.sum(red_m), np.sum(orange_m), np.sum(yellow_m),
        np.sum(green_m), np.sum(blue_m)
    ], dtype=np.float32) / float(N)

    # 1.3 Màu trung bình (3 giá trị - Trang 22)
    a_bar = np.mean(anh_lab[:, :, 1])
    b_bar = np.mean(anh_lab[:, :, 2])
    S_bar = np.mean(S)
    mean_color_3 = np.array([(a_bar + 128.0) / 255.0, (b_bar + 128.0) / 255.0, S_bar / 255.0], dtype=np.float32)

    vec_color = np.concatenate([hsv_hist_27, color_ratio_5, mean_color_3]).astype(np.float32) # 35D

    # =========================================================================
    # 2. CẤU TRÚC KHÔNG GIAN & CẠNH (Mục 2.3 & Mục 2.5)
    # =========================================================================
    Gx = cv2.Sobel(anh_xam_mo_5x5, cv2.CV_32F, 1, 0, ksize=3)
    Gy = cv2.Sobel(anh_xam_mo_5x5, cv2.CV_32F, 0, 1, ksize=3)
    g = cv2.magnitude(Gx, Gy)

    # 2.1 Vị trí chân trời và độ rõ chân trời (2 giá trị - Trang 24)
    p_profile = np.mean(np.abs(Gy), axis=1)
    p_smooth = np.convolve(p_profile, np.ones(5) / 5.0, mode='same')
    h_start, h_end = int(0.1 * 180), int(0.9 * 180)
    p_roi = p_smooth[h_start:h_end]
    r_best = h_start + np.argmax(p_roi)
    horizon_pos = (r_best + 0.5) / 180.0
    p_max = np.max(p_roi)
    p_mean = np.mean(p_roi)
    horizon_clarity = (p_max - p_mean) / (p_max + 1e-6)
    # Kế hoạch 2.3.2: vị trí hiệu chỉnh theo độ rõ, độ rõ ~ 0 thì về 0,5
    horizon_pos = 0.5 + (horizon_pos - 0.5) * horizon_clarity

    # 2.2 Tỉ lệ bầu trời (1 giá trị - Trang 25, 26)
    mu_I = np.mean(anh_xam) / 255.0
    is_green = (Hd >= 70) & (Hd < 170) & (S >= 40)
    sky_cand = (g < 10) if mu_I < 0.25 else ((g < 20) & (V >= 80) & (~is_green))
    k_morph = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    sky_morph = cv2.morphologyEx(cv2.morphologyEx(sky_cand.astype(np.uint8)*255, cv2.MORPH_CLOSE, k_morph), cv2.MORPH_OPEN, k_morph)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(sky_morph)
    sky_mask = np.zeros_like(sky_morph)
    for lbl in range(1, num_l):
        if stats[lbl, cv2.CC_STAT_AREA] >= 576 and np.any(labels[0, :] == lbl):
            sky_mask[labels == lbl] = 255
    sky_ratio = np.sum(sky_mask > 0) / float(N)

    # 2.3 Độ gồ ghề và tỉ lệ bậc nhảy viền trời (2 giá trị - Trang 36)
    if sky_ratio < 0.02:
        roughness, jump_ratio = 0.0, 0.0
    else:
        y_depth = np.zeros(320, dtype=np.float32)
        for c in range(320):
            idx_zero = np.where(sky_mask[:, c] == 0)[0]
            y_depth[c] = float(idx_zero[0]) if len(idx_zero) > 0 else 180.0
        diffs = np.abs(np.diff(y_depth / 180.0))
        roughness = float(np.mean(diffs))
        jump_ratio = float(np.mean(diffs > 0.05))

    # 2.4 Canny tự thích ứng & Mật độ cạnh (Trang 33)
    m_val = np.median(anh_xam_mo_5x5)
    T_low = max(10.0, 0.67 * m_val)
    T_high = max(30.0, 1.33 * m_val)
    canny = cv2.Canny(anh_xam_mo_5x5, int(T_low), int(T_high), L2gradient=True)
    edge_density = np.sum(canny > 0) / float(N)

    # 2.5 Biểu đồ hướng cạnh 8 hướng & Độ sắc cạnh (Trang 34, 35)
    edge_pts = (canny > 0)
    if not np.any(edge_pts):
        edge_hist_8 = np.ones(8, dtype=np.float32) / 8.0
        edge_sharpness = 0.0
    else:
        angles = cv2.cartToPolar(Gx, Gy, angleInDegrees=True)[1] % 180.0
        edge_k = np.floor(((angles[edge_pts] + 11.25) % 180.0) / 22.5).astype(int)
        h_k = np.bincount(edge_k, weights=g[edge_pts], minlength=8)
        tot_h = np.sum(h_k)
        edge_hist_8 = (h_k / (tot_h + 1e-6)) if tot_h > 1e-6 else np.ones(8, dtype=np.float32) / 8.0
        edge_sharpness = float(np.sum(g[edge_pts] >= 2.0 * T_high)) / float(np.sum(edge_pts))

    # 2.6 Độ sáng lưới 3x3 đã trừ trung bình (9 giá trị - Trang 27)
    u_grid = [np.mean(cell) / 255.0 for r_b in np.array_split(anh_xam, 3, axis=0) for cell in np.array_split(r_b, 3, axis=1)]
    u_grid = np.array(u_grid, dtype=np.float32)
    grid_9 = u_grid - np.mean(u_grid)

    # =========================================================================
    # 3. NHÓM ĐỘ SÁNG VÀ TƯƠNG PHẢN (8 giá trị - Mục 2.4)
    # =========================================================================
    mean_bright = mu_I
    sigma = np.std(anh_xam)
    c_std = min(1.0, 2.0 * sigma / 255.0)
    p5, p95 = np.percentile(anh_xam, [5, 95])
    c_dyn = (p95 - p5) / 255.0

    # Vùng sáng mạnh 5 chỉ số (Trang 30, 31)
    glare_cand = (anh_xam_mo_5x5 >= 240) | ((S >= 150) & (V >= 200))
    k_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    glare_opened = cv2.morphologyEx(glare_cand.astype(np.uint8)*255, cv2.MORPH_OPEN, k_el)
    num_gl, labels_gl, stats_gl, cens_gl = cv2.connectedComponentsWithStats(glare_opened)
    if num_gl <= 1 or stats_gl[1:, cv2.CC_STAT_AREA].max() < 115:
        glare_5 = [0.0, 0.5, 0.5, 0.0, 0.0]
    else:
        areas = stats_gl[1:, cv2.CC_STAT_AREA]
        max_idx = 1 + np.argmax(areas)
        g_area = areas[max_idx - 1] / float(N)
        cx, cy = cens_gl[max_idx]
        g_cx, g_cy = (cx + 0.5) / 320.0, (cy + 0.5) / 180.0
        mask_M = (labels_gl == max_idx).astype(np.uint8)
        cnts, _ = cv2.findContours(mask_M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        g_circ = 0.0
        if cnts:
            cnt = max(cnts, key=cv2.contourArea)
            A, P = cv2.contourArea(cnt), cv2.arcLength(cnt, True)
            g_circ = min(1.0, (4.0 * np.pi * A) / (P * P + 1e-6))
        dil21 = cv2.dilate(mask_M, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
        dil41 = cv2.dilate(mask_M, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
        ring, far_r = (dil21 > 0) & (mask_M == 0), (dil41 == 0)
        g_halo = max(0.0, min(1.0, (np.mean(anh_xam[ring]) - np.mean(anh_xam[far_r])) / 255.0)) if np.any(ring) and np.any(far_r) else 0.0
        glare_5 = [g_area, g_cx, g_cy, g_circ, g_halo]

    # =========================================================================
    # 4. NHÓM KẾT CẤU (64 giá trị - Mục 2.6)
    # =========================================================================
    lap = cv2.Laplacian(anh_xam_mo_3x3.astype(np.float32) / 255.0, cv2.CV_32F, ksize=1)
    smoothness = 1.0 / (1.0 + config.SMOOTHNESS_K * float(np.var(lap)))

    hist_gray = np.bincount(anh_xam_mo_3x3.ravel(), minlength=256)
    p_gray = hist_gray / float(N)
    p_pos = p_gray[p_gray > 0]
    entropy = - np.sum(p_pos * np.log2(p_pos)) / 8.0

    lbp = skimage.feature.local_binary_pattern(anh_xam_mo_3x3, P=8, R=1, method='nri_uniform')
    lbp_in = lbp[1:-1, 1:-1].astype(int)
    lbp_59 = np.bincount(lbp_in.ravel(), minlength=59) / float(lbp_in.size)

    Q_glcm = anh_xam_mo_3x3 // 16
    P_glcm = skimage.feature.graycomatrix(Q_glcm, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], levels=16, symmetric=True, normed=True)
    P_avg = np.mean(P_glcm[:, :, 0, :], axis=2)
    i_ind, j_ind = np.indices((16, 16))
    diff_sq = (i_ind - j_ind) ** 2
    glcm_contrast = np.sum(P_avg * diff_sq) / 225.0
    glcm_homogeneity = np.sum(P_avg / (1.0 + diff_sq))
    glcm_energy = np.sqrt(np.sum(P_avg ** 2))
    glcm_3 = [glcm_contrast, glcm_homogeneity, glcm_energy]

    # =========================================================================
    # 5. GHÉP 4 BỘ & BỘ GỘP 131 CHIỀU (Mục 2.7)
    # =========================================================================
    vec_light = np.array([mean_bright, c_std, c_dyn] + glare_5 + list(grid_9), dtype=np.float32)  # 17D
    vec_layout = np.array([horizon_pos, horizon_clarity, sky_ratio, roughness, jump_ratio] + list(edge_hist_8), dtype=np.float32)  # 13D
    vec_texture = np.array([edge_density, edge_sharpness, smoothness, entropy] + list(lbp_59) + glcm_3, dtype=np.float32)  # 66D
    vec_combined = np.concatenate([vec_color, vec_light, vec_layout, vec_texture]).astype(np.float32)  # 131D

    return vec_color, vec_light, vec_layout, vec_texture, vec_combined
