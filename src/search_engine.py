"""
search_engine.py
Tìm kiếm theo Kế hoạch BTL (MongoDB chỉ lưu; phép so khớp chạy bằng numpy).

Quy trình cho 1 ảnh truy vấn Q:
  1. Cắt giữa 16:9, đổi về 320x180, trích 131 đặc trưng thô (cùng hàm với khung trong CSDL).
  2. Chuẩn hóa 37 chiều vô hướng: x' = clip((x - p01) / (p99 - p01), 0, 1), tham số lấy từ feature_dim.
     94 chiều lược đồ giữ nguyên.
  3. Nhân từng bộ với w_b / s_b (feature_set), nối thành vector gộp q_all.
  4. D(Q, K) = L1(q_all, f_all) = sum_b w_b * L1_b(Q, K) / s_b.
  5. D(Q, V) = min D(Q, K) trên các keyframe của V;  S(Q, V) = 1 / (1 + D(Q, V)).
  6. Sắp tăng dần theo D (tức giảm dần theo S), lấy Top K.
"""
import cv2
import numpy as np
import config
from keyframe_extractor import crop_and_resize_frame, extract_keyframes_from_video
from feature_extractor import extract_131_features
from database_manager import MongoDatabaseManager

SET_NAMES = [s[0] for s in config.FEATURE_SETS]
SET_SLICES = {n: slice(first, first + d) for n, first, d in config.FEATURE_SETS}
SET_DIMS = {n: d for n, _, d in config.FEATURE_SETS}
SET_LABELS = {
    "color": ("Màu sắc", "vec_color"),
    "light": ("Ánh sáng", "vec_light"),
    "layout": ("Bố cục", "vec_layout"),
    "surface": ("Bề mặt / kết cấu", "vec_texture"),
}


# ---------------------------------------------------------------- tiện ích
def apply_norm(raw, lo, hi, mask):
    """Chuẩn hóa các chiều có mask=True; chiều còn lại giữ nguyên. raw: (131,) hoặc (N,131)."""
    out = np.array(raw, dtype=np.float64)
    out[..., mask] = np.clip((out[..., mask] - lo[mask]) / (hi[mask] - lo[mask]), 0.0, 1.0)
    return out


def split_parts(X):
    return {n: X[..., SET_SLICES[n]] for n in SET_NAMES}


def part_distance(F, q, metric="l1"):
    if metric == "l1":
        return np.abs(F - q).sum(axis=1)
    if metric == "l2":
        return np.sqrt(((F - q) ** 2).sum(axis=1))
    if metric == "cosine":
        den = np.linalg.norm(F, axis=1) * np.linalg.norm(q) + 1e-12
        return 1.0 - (F @ q) / den
    raise ValueError(f"Độ đo không hỗ trợ: {metric}")


def compute_scales(parts, video_idx, metric="l1",
                   n_pairs=config.SCALE_N_PAIRS, seed=config.RANDOM_SEED):
    """Thang s của từng bộ = khoảng cách trung bình giữa các cặp keyframe NGẪU NHIÊN KHÁC VIDEO."""
    rng = np.random.default_rng(seed)
    n = len(video_idx)
    a = rng.integers(0, n, size=n_pairs * 3)
    b = rng.integers(0, n, size=n_pairs * 3)
    ok = video_idx[a] != video_idx[b]
    a, b = a[ok][:n_pairs], b[ok][:n_pairs]
    if len(a) == 0:
        raise RuntimeError("Cần ít nhất 2 video để tính thang s.")
    scales = {}
    for name, F in parts.items():
        Fa, Fb = F[a], F[b]
        if metric == "l1":
            d = np.abs(Fa - Fb).sum(axis=1)
        elif metric == "l2":
            d = np.sqrt(((Fa - Fb) ** 2).sum(axis=1))
        else:
            d = 1.0 - (Fa * Fb).sum(1) / (np.linalg.norm(Fa, axis=1) * np.linalg.norm(Fb, axis=1) + 1e-12)
        scales[name] = max(float(d.mean()), 1e-9)
    return scales


def top_videos(D, index, k, exclude_source=None):
    """D: khoảng cách từng keyframe. Trả về [(chỉ số keyframe, chỉ số video, D)] đã gộp theo video (min)."""
    order = np.argsort(D, kind="stable")
    seen, out = set(), []
    for i in order:
        v = int(index.video_idx[i])
        if v in seen:
            continue
        seen.add(v)
        if exclude_source is not None and index.video_source[v] == exclude_source:
            continue
        out.append((int(i), v, float(D[i])))
        if len(out) >= k:
            break
    return out


# ----------------------------------------------------------------- chỉ mục
class SearchIndex:
    def __init__(self, data):
        if data is None:
            raise RuntimeError("Chưa có chỉ mục. Hãy nạp video rồi chạy build_index.py (menu mục 3).")
        dims = data["dims"]
        self.lo = np.array([d["lo"] for d in dims], dtype=np.float64)
        self.hi = np.array([d["hi"] for d in dims], dtype=np.float64)
        self.mask = np.array([d["norm_type"] in ("percentile", "minmax") for d in dims])
        sets = {s["set_name"]: s for s in data["sets"]}
        self.scale = {n: float(sets[n]["scale"]) for n in SET_NAMES}
        self.weight = {n: float(sets[n]["weight"]) for n in SET_NAMES}

        self.videos = data["videos"]
        pos = {v["video_id"]: i for i, v in enumerate(self.videos)}
        self.video_class = [v["class_label"] for v in self.videos]
        self.video_source = [v.get("source_id") for v in self.videos]

        kfs = [k for k in data["keyframes"] if k["video_id"] in pos]
        if not kfs or any("f_all" not in k for k in kfs):
            raise RuntimeError("Có keyframe chưa được chuẩn hóa. Hãy chạy build_index.py.")
        self.kf_ids = [k["keyframe_id"] for k in kfs]
        self.video_idx = np.array([pos[k["video_id"]] for k in kfs])
        self.kf_time = [k.get("timestamp") for k in kfs]
        self.kf_path = [k.get("image_path") for k in kfs]
        self.R = np.array([k["f_raw"] for k in kfs], dtype=np.float64)
        self.F = {n: np.array([k["f_" + n] for k in kfs], dtype=np.float64) for n in SET_NAMES}
        self.F_all = np.array([k["f_all"] for k in kfs], dtype=np.float64)
        self._scale_cache = {"l1": self.scale}

    def normalize(self, raw):
        return apply_norm(raw, self.lo, self.hi, self.mask)

    def embed_raw(self, raw131):
        """Đặc trưng thô 131 -> (các bộ đã chuẩn hóa, vector gộp q_all)."""
        parts = split_parts(self.normalize(raw131))
        q_all = np.concatenate([self.weight[n] / self.scale[n] * parts[n] for n in SET_NAMES])
        return parts, q_all

    def scale_for(self, metric):
        if metric not in self._scale_cache:
            self._scale_cache[metric] = compute_scales(self.F, self.video_idx, metric)
        return self._scale_cache[metric]

    def part_dists(self, q_parts, metric="l1", scales=None):
        scales = scales or self.scale_for(metric)
        return {n: part_distance(self.F[n], q_parts[n], metric) / scales[n] for n in SET_NAMES}

    def format(self, tops):
        res = []
        for i, v, d in tops:
            vid = self.videos[v]
            res.append({
                "video_id": vid["video_id"],
                "file_name": vid["file_name"],
                "video_path": vid["file_path"],
                "class_label": vid["class_label"],
                "source_id": vid.get("source_id"),
                "best_keyframe_path": self.kf_path[i],
                "best_keyframe_time": self.kf_time[i],
                "distance": d,
                "similarity": 1.0 / (1.0 + d),
            })
        return res


def get_index(db_manager):
    if db_manager._search_index is None:
        db_manager._search_index = SearchIndex(db_manager.load_search_index())
    return db_manager._search_index


def _distance(index, q_parts, q_all, metric, weights):
    if metric == "l1" and weights is None:
        return np.abs(index.F_all - q_all).sum(axis=1)       # đường nhanh: dùng f_all đã lưu
    pd = index.part_dists(q_parts, metric)
    w = weights or index.weight
    return sum(w.get(n, 0.0) * pd[n] for n in SET_NAMES if w.get(n, 0.0) > 0)


def _feature_breakdown(index, keyframe_index, part_dists, total_distance, weights):
    active_weights = weights or index.weight
    groups = []
    for name in SET_NAMES:
        normalized_distance = float(part_dists[name][keyframe_index])
        weight = float(active_weights.get(name, 0.0))
        contribution = weight * normalized_distance if weight > 0 else 0.0
        label, vector_name = SET_LABELS[name]
        groups.append({
            "name": label,
            "vector_name": vector_name,
            "dimensions": SET_DIMS[name],
            "normalized_distance": normalized_distance,
            "similarity": 1.0 / (1.0 + normalized_distance),
            "weight": weight,
            "contribution": contribution,
            "distance_share": (
                100.0 * contribution / total_distance if total_distance > 0 else 0.0
            ),
        })

    return {
        "groups": groups,
        "combined": {
            "name": "Bộ gộp",
            "vector_name": "vec_combined",
            "dimensions": config.DIM_COMBINED,
            "similarity": 1.0 / (1.0 + total_distance),
            "distance": total_distance,
        },
    }


# ----------------------------------------------------------------- tìm kiếm
def search_top_5_by_image(query_image_path, db_manager=None, top_k=5, metric="l1", weights=None,
                          include_breakdown=False):
    """Đầu vào 1 ảnh -> top_k video giống nhất, giảm dần theo độ tương đồng (Mục 4 đề bài)."""
    should_close = db_manager is None
    if should_close:
        db_manager = MongoDatabaseManager()
    try:
        index = get_index(db_manager)
        img = cv2.imread(query_image_path)
        if img is None:
            raise ValueError(f"Không thể đọc file ảnh: {query_image_path}")
        raw = extract_131_features(crop_and_resize_frame(img))[4]
        q_parts, q_all = index.embed_raw(raw)
        D = _distance(index, q_parts, q_all, metric, weights)
        tops = top_videos(D, index, top_k)
        results = index.format(tops)
        if include_breakdown:
            part_dists = index.part_dists(q_parts, metric)
            for result, (keyframe_index, _, distance) in zip(results, tops):
                result["feature_breakdown"] = _feature_breakdown(
                    index, keyframe_index, part_dists, distance, weights
                )
        return results
    finally:
        if should_close:
            db_manager.close()


def search_top_5_by_video(query_video_path, db_manager=None, top_k=5, metric="l1", weights=None):
    """Mở rộng: đầu vào là video. D của keyframe CSDL = min trên các keyframe truy vấn."""
    should_close = db_manager is None
    if should_close:
        db_manager = MongoDatabaseManager()
    try:
        index = get_index(db_manager)
        _, _, q_kfs = extract_keyframes_from_video(query_video_path)
        if not q_kfs:
            print("[-] Video truy vấn không trích xuất được keyframe!")
            return []
        Ds = []
        for _, frame in q_kfs:
            raw = extract_131_features(frame)[4]
            q_parts, q_all = index.embed_raw(raw)
            Ds.append(_distance(index, q_parts, q_all, metric, weights))
        return index.format(top_videos(np.minimum.reduce(Ds), index, top_k))
    finally:
        if should_close:
            db_manager.close()
