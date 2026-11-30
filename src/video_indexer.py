"""
video_indexer.py
Nhiệm vụ: Module điều phối nhận ĐẦU VÀO LÀ CÁC FILE VIDEO (.mp4) từ 17 thư mục phong cảnh,
tự động trích xuất keyframes, trích 131 đặc trưng và lưu vào CSDL MongoDB
(bảng videos + bảng keyframes liên kết qua video_id).
"""
import os
import cv2
from pathlib import Path
import config
from keyframe_extractor import extract_keyframes_from_video
from feature_extractor import extract_131_features
from database_manager import MongoDatabaseManager, make_video_id

def index_single_video(video_path, class_label, db_manager, output_dir=config.KEYFRAMES_DIR):
    """
    XỬ LÝ ĐẦU VÀO LÀ 1 FILE VIDEO (.mp4):
    1. Đọc video và trích chọn tối đa 5 Keyframes (Mục 1.4)
    2. Trích xuất 131 đặc trưng (Chương 2)
    3. Lưu 1 bản ghi video + các bản ghi keyframe vào MongoDB (Mục 1.5)
    """
    if not os.path.isfile(video_path):
        print(f"[-] Không tìm thấy file: {video_path}")
        return False

    file_name = os.path.basename(video_path)
    video_id = make_video_id(class_label, file_name)
    print(f"\n[+] Đang xử lý video: {file_name} | Lớp: [{class_label}]...")

    # 1. Trích xuất Keyframes theo thuật toán Mục 1.4
    duration, fps, keyframes = extract_keyframes_from_video(video_path)
    if not keyframes:
        print(f"[-] Video {file_name} không trích xuất được khung hình nào!")
        return False

    print(f"    -> Đã trích chọn {len(keyframes)} khung hình đại diện (Keyframes).")

    # 2. Xử lý từng Keyframe và trích rút 131 đặc trưng
    os.makedirs(output_dir, exist_ok=True)
    video_stem = Path(file_name).stem
    keyframe_docs = []

    for idx, (timestamp, kf_frame) in enumerate(keyframes):
        # Lưu file ảnh keyframe (tên có kèm lớp để không trùng giữa các lớp)
        kf_filename = f"{class_label}_{video_stem}_kf{idx+1}_t{timestamp:.1f}s.jpg"
        kf_full_path = os.path.join(output_dir, kf_filename)
        cv2.imwrite(kf_full_path, kf_frame)

        c_vec, l_vec, lay_vec, t_vec, comb_vec = extract_131_features(kf_frame)

        keyframe_docs.append({
            "keyframe_id": f"{video_id}#{idx+1}",
            "video_id": video_id,                      # khóa ngoại tới bảng videos
            "keyframe_index": idx + 1,
            "timestamp": round(float(timestamp), 2),
            "image_path": os.path.abspath(kf_full_path),
            "features": {
                "color": c_vec.tolist(),       # 35 số thực
                "light": l_vec.tolist(),       # 17 số thực
                "layout": lay_vec.tolist(),    # 13 số thực
                "texture": t_vec.tolist(),     # 66 số thực
                "combined": comb_vec.tolist()  # 131 số thực
            }
        })

    # 3. Bản ghi video
    video_doc = {
        "video_id": video_id,
        "file_name": file_name,
        "file_path": os.path.abspath(video_path),
        "class_label": class_label,
        "duration": round(float(duration), 2),
        "fps": round(float(fps), 2),
        "num_keyframes": len(keyframe_docs)
    }

    # 4. Ghi vào MongoDB
    db_manager.insert_or_update_video(video_doc, keyframe_docs)
    print(f"    -> Đã nạp thành công vào MongoDB cho [{video_id}].")
    return True

def index_dataset_folder(dataset_dir=config.DATASET_DIR, db_manager=None):
    """
    XỬ LÝ ĐẦU VÀO LÀ THƯ MỤC DATASET GỒM 17 THƯ MỤC PHONG CẢNH:
    Quét qua toàn bộ các thư mục con: Antarctica, Autumn, Beach, Cities, ...
    và tự động nạp tất cả các file video mp4 vào MongoDB.
    """
    should_close_db = False
    if db_manager is None:
        db_manager = MongoDatabaseManager()
        should_close_db = True

    ok, msg = db_manager.check_connection()
    if not ok:
        print(f"[-] LỖI KẾT NỐI: {msg}")
        print("[-] Vui lòng kiểm tra dịch vụ MongoDB đã được khởi động chưa.")
        return 0

    valid_exts = {".mp4", ".avi", ".mov", ".mkv"}
    total_indexed = 0

    print(f"\n============================================================")
    print(f"BẮT ĐẦU QUY TRÌNH NẠP KHO VIDEO VÀO MONGODB TỪ:")
    print(f"-> {dataset_dir}")
    print(f"============================================================")

    subdirs = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
    print(f"[+] Tìm thấy {len(subdirs)} thư mục thể loại cảnh: {subdirs}\n")

    for class_name in sorted(subdirs):
        class_folder = os.path.join(dataset_dir, class_name)
        files = [f for f in os.listdir(class_folder) if Path(f).suffix.lower() in valid_exts]
        print(f"\n>>> [LỚP: {class_name}] Có {len(files)} video...")

        for f in files:
            video_full_path = os.path.join(class_folder, f)
            success = index_single_video(
                video_path=video_full_path,
                class_label=class_name,
                db_manager=db_manager
            )
            if success:
                total_indexed += 1

    if should_close_db:
        db_manager.close()

    print(f"\n============================================================")
    print(f"[HOÀN TẤT] Đã nạp {total_indexed} video vào MongoDB!")
    print(f"============================================================")
    return total_indexed