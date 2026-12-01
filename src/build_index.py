"""
build_index.py
Dựng chỉ mục sau khi nạp video (theo Kế hoạch BTL):
  1. Tính p01, p99 (và median) cho 37 chiều vô hướng; 94 chiều lược đồ giữ nguyên.
  2. Chuẩn hóa -> 4 vector bộ (f_color, f_light, f_layout, f_surface).
  3. Thang s của từng bộ = L1 trung bình của 10000 cặp keyframe ngẫu nhiên khác video.
  4. f_all = [w_color/s_color * f_color, ..., w_surface/s_surface * f_surface].
  5. Ghi feature_dim (131 dòng), feature_set (4 dòng) và các vector vào MongoDB.
  6. Kiểm tra CSDL (6 điểm).

Dùng:
    python build_index.py                              # dựng lại toàn bộ, trọng số 0,25 mỗi bộ
    python build_index.py --weights 0.3 0.2 0.3 0.2    # đặt trọng số (màu, sáng, bố cục, bề mặt)
    python build_index.py --weights-only --weights ... # chỉ đổi trọng số, giữ nguyên chuẩn hóa và thang s
    python build_index.py --verify                     # chỉ kiểm tra CSDL
"""
import argparse
import numpy as np
import config
from database_manager import MongoDatabaseManager
from search_engine import (SET_NAMES, SET_SLICES, apply_norm, split_parts,
                           compute_scales, SearchIndex, top_videos)
from inspect_video import build_feature_names


def _make_all(parts, scale, weight):
    return np.concatenate([weight[n] / scale[n] * parts[n] for n in SET_NAMES], axis=1)


def build_index(db, weights=None):
    ids, vids, raw = db.load_raw_keyframes()
    n = len(ids)
    if n == 0:
        print("[-] Chưa có keyframe. Hãy nạp video trước.")
        return False
    if not np.all(np.isfinite(raw)):
        print("[-] Có giá trị NaN/Inf trong f_raw.")
        return False
    weights = weights or dict(config.DEFAULT_WEIGHTS)
    print(f"[+] {n} keyframe, {len(set(vids))} video.")

    # 1. thống kê từng chiều
    c, l, y, t = build_feature_names()
    names = c + l + y + t
    set_of = {}
    for sname, first, d in config.FEATURE_SETS:
        for i in range(first, first + d):
            set_of[i] = sname
    hist = set(config.HIST_DIMS)
    dim_docs, lo, hi, mask = [], np.zeros(131), np.ones(131), np.zeros(131, dtype=bool)
    for i in range(131):
        col = raw[:, i]
        doc = {"dim_index": i, "name": names[i], "set_name": set_of[i],
               "is_hist": i in hist, "median": float(np.median(col)),
               "min": float(col.min()), "max": float(col.max())}
        if i in hist:
            doc.update(norm_type="hist", p01=0.0, p99=1.0, lo=0.0, hi=1.0)
        else:
            p01, p99 = np.percentile(col, [config.PCT_LOW, config.PCT_HIGH])
            doc.update(p01=float(p01), p99=float(p99))
            if p99 - p01 >= config.DEGENERATE_EPS:
                doc.update(norm_type="percentile", lo=float(p01), hi=float(p99))
            elif col.max() - col.min() >= config.DEGENERATE_EPS:
                doc.update(norm_type="minmax", lo=float(col.min()), hi=float(col.max()))
            else:
                doc.update(norm_type="raw", lo=0.0, hi=1.0)
        lo[i], hi[i] = doc["lo"], doc["hi"]
        mask[i] = doc["norm_type"] in ("percentile", "minmax")
        dim_docs.append(doc)

    degenerate = [d["name"] for d in dim_docs if d["norm_type"] == "raw"]
    minmax = [d["name"] for d in dim_docs if d["norm_type"] == "minmax"]
    if minmax:
        print(f"[!] {len(minmax)} chiều dùng min/max thay phân vị: {minmax}")
    if degenerate:
        print(f"[!] {len(degenerate)} chiều gần như hằng số, giữ nguyên: {degenerate}")

    # 2. chuẩn hóa
    parts = split_parts(apply_norm(raw, lo, hi, mask))

    # 3. thang s
    uniq = {v: i for i, v in enumerate(dict.fromkeys(vids))}
    video_idx = np.array([uniq[v] for v in vids])
    scale = compute_scales(parts, video_idx, "l1")
    print("[+] Thang s (L1 trung bình giữa cặp khác video):",
          {k: round(v, 4) for k, v in scale.items()})

    # 4. f_all
    f_all = _make_all(parts, scale, weights)

    # 5. ghi
    set_docs = [{"set_name": s, "first_dim": f, "n_dims": d,
                 "scale": float(scale[s]), "weight": float(weights[s])}
                for s, f, d in config.FEATURE_SETS]
    db.save_meta(dim_docs, set_docs)
    mats = {"f_" + s: parts[s] for s in SET_NAMES}
    mats["f_all"] = f_all
    db.save_derived(ids, mats)
    print("[+] Đã ghi feature_dim, feature_set và các vector chuẩn hóa vào MongoDB.")
    return True


def reweight(db, weights):
    """Chỉ đổi trọng số: giữ p01/p99 và s, tính lại f_all."""
    idx = SearchIndex(db.load_search_index())
    f_all = _make_all(idx.F, idx.scale, weights)
    db.save_derived(idx.kf_ids, {"f_all": f_all})
    for s in SET_NAMES:
        db.update_set_fields(s, {"weight": float(weights[s])})
    print(f"[+] Đã cập nhật trọng số {weights} và f_all.")


def verify_db(db):
    """Sáu điểm kiểm tra CSDL theo kế hoạch."""
    ok_all = True

    def report(name, ok, detail=""):
        nonlocal ok_all
        ok_all &= bool(ok)
        print(f"  [{'ĐẠT' if ok else 'LỖI'}] {name} {detail}")

    print("\nKIỂM TRA CSDL")
    by_class = db.count_by_class()
    n_vid = db.count_videos()
    small = {k: v for k, v in by_class.items() if v < 30}
    report("1. Số video >= 500 và mỗi lớp >= 30", n_vid >= 500 and not small,
           f"(video={n_vid}, lớp thiếu: {small if small else 'không'})")

    kc = db.keyframe_counts()
    bad = [v for v, c in kc.items() if not 1 <= c <= config.MAX_KEYFRAMES_PER_VIDEO]
    no_kf = n_vid - len(kc)
    report("2. Mỗi video có 1 đến 5 keyframe", not bad and no_kf == 0,
           f"(vi phạm={len(bad)}, video không có keyframe={no_kf})")

    try:
        idx = SearchIndex(db.load_search_index())
    except Exception as e:
        report("3-6. Nạp chỉ mục", False, f"({e})")
        return False
    finite = bool(np.isfinite(idx.R).all() and np.isfinite(idx.F_all).all())
    shape_ok = idx.R.shape[1] == 131 and idx.F_all.shape[1] == 131
    report("3. Vector đủ 131 giá trị, không NaN/Inf", finite and shape_ok, f"(N={len(idx.kf_ids)})")

    meta = db.load_meta()
    dims = meta["dims"]
    n_hist = sum(d["is_hist"] for d in dims)
    sc_bad = [d["name"] for d in dims if not d["is_hist"] and d["norm_type"] == "raw"]
    report("4. feature_dim: 131 dòng, 94 lược đồ, 37 vô hướng có p99 > p01",
           len(dims) == 131 and n_hist == 94 and not sc_bad,
           f"(lược đồ={n_hist}, chiều suy biến={sc_bad if sc_bad else 'không'})")

    rng = np.random.default_rng(config.RANDOM_SEED)
    sample = rng.choice(len(idx.kf_ids), size=min(20, len(idx.kf_ids)), replace=False)
    fails = 0
    for i in sample:
        D = np.abs(idx.F_all - idx.F_all[i]).sum(axis=1)
        top = top_videos(D, idx, 1)[0]
        own_min = D[idx.video_idx == idx.video_idx[i]].min()
        if not (top[2] < 1e-9 and own_min < 1e-9):
            fails += 1
    report("5. 20 keyframe tự truy vấn: khoảng cách tới chính nó = 0", fails == 0, f"(lỗi={fails})")

    wsum = sum(idx.weight.values())
    rng2 = np.random.default_rng(config.RANDOM_SEED + 1)
    a = rng2.integers(0, len(idx.kf_ids), 5000)
    b = rng2.integers(0, len(idx.kf_ids), 5000)
    ok = idx.video_idx[a] != idx.video_idx[b]
    means = {n: float(np.abs(idx.F[n][a[ok]] - idx.F[n][b[ok]]).sum(1).mean() / idx.scale[n])
             for n in SET_NAMES}
    report("6. Tổng trọng số = 1 và d/s trung bình mỗi bộ ≈ 1",
           abs(wsum - 1) < 1e-6 and all(0.9 <= m <= 1.1 for m in means.values()),
           f"(sum w={wsum:.3f}, d/s={ {k: round(v, 3) for k, v in means.items()} })")
    print(f"=> {'CSDL HỢP LỆ' if ok_all else 'CSDL CÓ LỖI, xem các dòng LỖI'}")
    return ok_all


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs=4, type=float, metavar=("MÀU", "SÁNG", "BỐ_CỤC", "BỀ_MẶT"))
    ap.add_argument("--weights-only", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    db = MongoDatabaseManager()
    ok, msg = db.check_connection()
    print(msg)
    if not ok:
        raise SystemExit(1)
    w = dict(zip(SET_NAMES, args.weights)) if args.weights else None
    if w and abs(sum(w.values()) - 1) > 1e-6:
        raise SystemExit("Tổng 4 trọng số phải bằng 1.")
    if args.verify:
        verify_db(db)
    elif args.weights_only:
        if not w:
            raise SystemExit("--weights-only cần kèm --weights.")
        reweight(db, w)
    else:
        if build_index(db, w):
            verify_db(db)
    db.close()
