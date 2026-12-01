"""
evaluate.py
Đánh giá hệ thống (Kế hoạch Mục 8) trên bộ ảnh truy vấn có nhãn.

Cấu trúc thư mục ảnh truy vấn:
    queries/giu_lai/<Lớp>/*.jpg   Tập A: khung lấy từ clip giữ lại (tên file dạng <nhãn>_<11 ký tự nguồn>_<số>.jpg)
    queries/ngoai/<Lớp>/*.jpg     Tập B: ảnh ngoài hoàn toàn (tập chính khi báo cáo)

Thí nghiệm:
    E1 từng bộ so với bộ gộp | E2 chọn trọng số (lưới 286 tổ hợp, chọn trên A, kiểm trên B)
    E3 vai trò chuẩn hóa      | E4 so sánh L1 / L2 / cosine | T thời gian

Dùng:  python evaluate.py --queries queries --out eval_results.csv
"""
import argparse
import csv
import itertools
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np

import config
from database_manager import MongoDatabaseManager, parse_source_info
from feature_extractor import extract_131_features
from keyframe_extractor import crop_and_resize_frame
from search_engine import (SET_NAMES, get_index, split_parts, compute_scales,
                           part_distance, top_videos)

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def key(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def group_of(cls_key):
    for g in config.CLASS_GROUPS:
        if cls_key in g:
            return frozenset(g)
    return frozenset({cls_key})


def load_queries(root, index):
    class_by_key = {key(c): c for c in set(index.video_class)}
    queries, t_extract = [], []
    for set_name, folder in (("A", "giu_lai"), ("B", "ngoai")):
        base = Path(root) / folder
        if not base.is_dir():
            continue
        for cdir in sorted(p for p in base.iterdir() if p.is_dir()):
            cls = class_by_key.get(key(cdir.name))
            if cls is None:
                print(f"[!] Thư mục lớp '{cdir.name}' không khớp lớp nào trong CSDL, bỏ qua.")
                continue
            for img_path in sorted(p for p in cdir.iterdir() if p.suffix.lower() in EXTS):
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                t0 = time.perf_counter()
                raw = extract_131_features(crop_and_resize_frame(img))[4].astype(np.float64)
                t_extract.append(time.perf_counter() - t0)
                src = parse_source_info(img_path.name)[0] if set_name == "A" else None
                queries.append({"set": set_name, "cls": cls, "path": str(img_path),
                                "source": src, "raw": raw})
    return queries, t_extract


def multi_source_classes(index):
    srcs = {}
    for c, s in zip(index.video_class, index.video_source):
        if s is not None:
            srcs.setdefault(c, set()).add(s)
    return {c for c, s in srcs.items() if len(s) >= 2}


def metrics(index, qs, dist_fn, k=5, exclude_source=False):
    p5, top1, hit, pg = [], [], [], []
    for q in qs:
        D = dist_fn(q)
        tops = top_videos(D, index, k, q["source"] if exclude_source else None)
        cls = [index.video_class[v] for _, v, _ in tops]
        if not cls:
            continue
        rel = [c == q["cls"] for c in cls]
        p5.append(sum(rel) / k)
        top1.append(rel[0])
        hit.append(any(rel))
        g = group_of(key(q["cls"]))
        pg.append(sum(key(c) in g for c in cls) / k)
    n = len(p5)
    f = lambda x: float(np.mean(x)) if x else float("nan")
    return {"n": n, "P5": f(p5), "Top1": f(top1), "Hit5": f(hit), "P5_nhom": f(pg)}


def fmt(m):
    return (f"n={m['n']:<4} P@5={m['P5']:.3f}  Top1={m['Top1']:.3f}  "
            f"Hit@5={m['Hit5']:.3f}  P@5(nhóm)={m['P5_nhom']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="queries")
    ap.add_argument("--out", default="eval_results.csv")
    args = ap.parse_args()

    db = MongoDatabaseManager()
    index = get_index(db)
    queries, t_extract = load_queries(args.queries, index)
    A = [q for q in queries if q["set"] == "A"]
    B = [q for q in queries if q["set"] == "B"]
    print(f"[+] CSDL: {len(index.videos)} video, {len(index.kf_ids)} keyframe | "
          f"Truy vấn: tập A={len(A)}, tập B={len(B)}")
    if not queries:
        print("[-] Không có ảnh truy vấn.")
        return

    multi = multi_source_classes(index)
    A_eval = [q for q in A if q["cls"] in multi]
    rows = []

    def record(exp, cfg, set_name, m):
        rows.append([exp, cfg, set_name, m["n"], f"{m['P5']:.4f}", f"{m['Top1']:.4f}",
                     f"{m['Hit5']:.4f}", f"{m['P5_nhom']:.4f}"])

    # Chuẩn bị khoảng cách theo từng bộ (đã chia thang s) cho L1
    for q in queries:
        q["parts"] = split_parts(index.normalize(q["raw"]))
        q["pd"] = index.part_dists(q["parts"], "l1")
    equal = {n: 0.25 for n in SET_NAMES}

    def wsum(w):
        return lambda q: sum(w[n] * q["pd"][n] for n in SET_NAMES if w[n] > 0)

    # ---- E1
    print("\n=== E1: từng bộ so với bộ gộp (L1, trọng số bằng nhau) ===")
    configs = [(n, {m: (1.0 if m == n else 0.0) for m in SET_NAMES}) for n in SET_NAMES]
    configs.append(("gộp 4 bộ", equal))
    for name, w in configs:
        for sname, qs, excl in (("A (khác nguồn)", A_eval, True), ("B", B, False)):
            if qs:
                m = metrics(index, qs, wsum(w), exclude_source=excl)
                print(f"{name:<10} {sname:<15} {fmt(m)}")
                record("E1", name, sname, m)

    # ---- E2
    print("\n=== E2: chọn trọng số (lưới bước 0,1, tổng = 1) ===")
    if A_eval:
        grid = [c for c in itertools.product(range(11), repeat=4) if sum(c) == 10]
        best = None
        for c in grid:
            w = {n: v / 10 for n, v in zip(SET_NAMES, c)}
            p5 = metrics(index, A_eval, wsum(w), exclude_source=True)["P5"]
            dev = sum((v - 0.25) ** 2 for v in w.values())
            cand = (p5, -dev, w)
            if best is None or cand[:2] > best[:2]:
                best = cand
        w_best = best[2]
        mA_eq = metrics(index, A_eval, wsum(equal), exclude_source=True)
        mA_b = metrics(index, A_eval, wsum(w_best), exclude_source=True)
        print(f"Trọng số bằng nhau  trên A: P@5={mA_eq['P5']:.3f}")
        print(f"Trọng số tốt nhất {tuple(round(w_best[n], 1) for n in SET_NAMES)} trên A: P@5={mA_b['P5']:.3f}")
        if B:
            mB_eq = metrics(index, B, wsum(equal))
            mB_b = metrics(index, B, wsum(w_best))
            gain = mB_b["P5"] - mB_eq["P5"]
            print(f"Kiểm trên B: bằng nhau P@5={mB_eq['P5']:.3f} | tốt nhất P@5={mB_b['P5']:.3f} (chênh {gain:+.3f})")
            record("E2", "bằng nhau", "B", mB_eq)
            record("E2", "tốt nhất " + str(tuple(round(w_best[n], 1) for n in SET_NAMES)), "B", mB_b)
            if gain >= 0.05:
                ws = " ".join(f"{w_best[n]:.2f}" for n in SET_NAMES)
                print(f"=> Chênh >= 0,05: nên áp dụng. Chạy: python build_index.py --weights-only --weights {ws}")
            else:
                print("=> Chênh < 0,05: giữ trọng số bằng nhau cho đơn giản.")
        record("E2", "bằng nhau", "A (khác nguồn)", mA_eq)
        record("E2", "tốt nhất", "A (khác nguồn)", mA_b)
    else:
        print("(Không có ảnh tập A thuộc lớp có >= 2 nguồn; bỏ qua E2.)")

    # ---- E3
    print("\n=== E3: vai trò của chuẩn hóa (trên tập B nếu có, ngược lại A) ===")
    qs3, excl3 = (B, False) if B else (A_eval, True)
    if qs3:
        m = metrics(index, qs3, wsum(equal), exclude_source=excl3)
        print(f"Đầy đủ (phân vị + thang s)     {fmt(m)}"); record("E3", "đầy đủ", "B/A", m)
        # không chuẩn hóa phân vị: dùng đặc trưng thô, thang s tính lại trên đặc trưng thô
        R = split_parts(index.R)
        sc_raw = compute_scales(R, index.video_idx, "l1")
        def d_raw(q):
            qr = split_parts(q["raw"])
            return sum(0.25 * part_distance(R[n], qr[n], "l1") / sc_raw[n] for n in SET_NAMES)
        m = metrics(index, qs3, d_raw, exclude_source=excl3)
        print(f"Bỏ chuẩn hóa phân vị           {fmt(m)}"); record("E3", "bỏ phân vị", "B/A", m)
        # không chia thang s
        def d_noscale(q):
            return sum(0.25 * part_distance(index.F[n], q["parts"][n], "l1") for n in SET_NAMES)
        m = metrics(index, qs3, d_noscale, exclude_source=excl3)
        print(f"Bỏ chia thang s                {fmt(m)}"); record("E3", "bỏ thang s", "B/A", m)

    # ---- E4
    print("\n=== E4: độ đo khoảng cách ===")
    if qs3:
        for metric in ("l1", "l2", "cosine"):
            sc = index.scale_for(metric)
            def d_met(q, metric=metric, sc=sc):
                pd = index.part_dists(q["parts"], metric, sc)
                return sum(0.25 * pd[n] for n in SET_NAMES)
            m = metrics(index, qs3, d_met, exclude_source=excl3)
            print(f"{metric:<8} {fmt(m)}"); record("E4", metric, "B/A", m)

    # ---- Thời gian
    print("\n=== Thời gian ===")
    t0 = time.perf_counter()
    for q in queries:
        qp, qa = index.embed_raw(q["raw"])
        top_videos(np.abs(index.F_all - qa).sum(axis=1), index, 5)
    t_search = (time.perf_counter() - t0) / len(queries)
    print(f"Trích 131 đặc trưng trung bình: {np.mean(t_extract) * 1000:.1f} ms/ảnh")
    print(f"Tìm kiếm quét tuần tự {len(index.kf_ids)} keyframe: {t_search * 1000:.2f} ms/truy vấn")

    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["thi_nghiem", "cau_hinh", "tap", "n", "P@5", "Top1", "Hit@5", "P@5_nhom"])
        wr.writerows(rows)
    print(f"\n[+] Đã lưu kết quả vào {os.path.abspath(args.out)}")
    db.close()


if __name__ == "__main__":
    main()
