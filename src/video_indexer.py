"""
video_indexer.py
Nạp video: trích keyframe (Mục 1.4), trích 131 đặc trưng thô (f_raw), lưu vào MongoDB.
Sau khi nạp xong cần chạy build_index.py để chuẩn hóa và tạo f_all.
"""
import os
import cv2
from pathlib import Path
import config
from keyframe_extractor import extract_keyframes_from_video
from feature_extractor import extract_131_features
from database_manager import MongoDatabaseManager, make_video_id, parse_source_info


def index_single_video(video_path, class_label, db_manager, output_dir=config.KEYFRAMES_DIR):
    if not os.path.isfile(video_path):
        print(f"[-] Không tìm thấy file: {video_path}")
        return False

    file_name = os.path.basename(video_path)
    video_id = make_video_id(class_label, file_name)
    print(f"\n[+] Đang xử lý video: {file_name} | Lớp: [{class_label}]...")

    duration, fps, keyframes = extract_keyframes_from_video(video_path)
    if not keyframes:
        print(f"[-] Video {file_name} không trích xuất được khung hình nào!")
        return False
    print(f"    -> Đã trích chọn {len(keyframes)} khung hình đại diện (Keyframes).")

    os.makedirs(output_dir, exist_ok=True)
    video_stem = Path(file_name).stem
    keyframe_docs = []
    for idx, (timestamp, kf_frame) in enumerate(keyframes):
        kf_filename = f"{class_label}_{video_stem}_kf{idx+1}_t{timestamp:.1f}s.jpg"
        kf_full_path = os.path.join(output_dir, kf_filename)
        cv2.imwrite(kf_full_path, kf_frame)

        comb_vec = extract_131_features(kf_frame)[4]
        keyframe_docs.append({
            "keyframe_id": f"{video_id}#{idx+1}",
            "video_id": video_id,
            "keyframe_index": idx + 1,
            "timestamp": round(float(timestamp), 2),
            "image_path": os.path.abspath(kf_full_path),
            "f_raw": comb_vec.tolist(),      # 131 giá trị thô
        })

    source_id, clip_no = parse_source_info(file_name)
    video_doc = {
        "video_id": video_id,
        "file_name": file_name,
        "file_path": os.path.abspath(video_path),
        "class_label": class_label,
        "source_id": source_id,
        "clip_no": clip_no,
        "duration": round(float(duration), 2),
        "fps": round(float(fps), 2),
        "num_keyframes": len(keyframe_docs),
    }
    db_manager.insert_or_update_video(video_doc, keyframe_docs)
    print(f"    -> Đã nạp thành công vào MongoDB cho [{video_id}].")
    return True


def index_dataset_folder(dataset_dir=config.DATASET_DIR, db_manager=None):
    should_close_db = False
    if db_manager is None:
        db_manager = MongoDatabaseManager()
        should_close_db = True

    ok, msg = db_manager.check_connection()
    if not ok:
        print(f"[-] LỖI KẾT NỐI: {msg}")
        return 0

    valid_exts = {".mp4", ".avi", ".mov", ".mkv"}
    total_indexed = 0
    print(f"\nBẮT ĐẦU NẠP VIDEO VÀO MONGODB TỪ: {dataset_dir}")
    subdirs = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
    print(f"[+] Tìm thấy {len(subdirs)} thư mục lớp: {subdirs}\n")

    for class_name in sorted(subdirs):
        class_folder = os.path.join(dataset_dir, class_name)
        files = [f for f in os.listdir(class_folder) if Path(f).suffix.lower() in valid_exts]
        print(f"\n>>> [LỚP: {class_name}] Có {len(files)} video...")
        for f in files:
            if index_single_video(os.path.join(class_folder, f), class_name, db_manager):
                total_indexed += 1

    if should_close_db:
        db_manager.close()
    print(f"\n[HOÀN TẤT] Đã nạp {total_indexed} video. Hãy chạy build_index.py để chuẩn hóa và tạo chỉ mục.")
    return total_indexed
