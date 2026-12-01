"""
main.py
Menu console: nạp video, dựng chỉ mục, kiểm tra CSDL, tìm kiếm Top 5 bằng ảnh / video.
"""
import os
import sys
import config
from database_manager import MongoDatabaseManager
from video_indexer import index_single_video, index_dataset_folder
from search_engine import search_top_5_by_image, search_top_5_by_video
from build_index import build_index, verify_db


def print_search_results(results):
    if not results:
        print("[-] Không tìm thấy kết quả nào.")
        return
    print()
    print("=" * 92)
    print(f"{'HẠNG':<6}{'TÊN VIDEO':<38}{'NHÃN LỚP':<16}{'KHOẢNG CÁCH D':<15}{'ĐỘ TƯƠNG ĐỒNG':<12}")
    print("=" * 92)
    for rank, res in enumerate(results, start=1):
        v_name = os.path.basename(res['video_path'])
        print(f"{rank:<6}{v_name:<38}{res['class_label']:<16}{res['distance']:<15.4f}"
              f"{res['similarity'] * 100:.2f}%")
        print(f"       -> Keyframe khớp nhất: {os.path.basename(res['best_keyframe_path'])}"
              f" (giây {res['best_keyframe_time']})")
    print("=" * 92)


def main():
    db = MongoDatabaseManager()
    ok, msg = db.check_connection()
    if not ok:
        print(f"\n[!] LỖI: {msg}")
        print("[!] Vui lòng khởi động MongoDB trước khi chạy chương trình.")
        sys.exit(1)
    print(f"[+] {msg}")

    while True:
        print("\n--- CHỌN CHỨC NĂNG ---")
        print("  1. Nạp một file video vào MongoDB")
        print("  2. Nạp toàn bộ Dataset 17 lớp vào MongoDB")
        print("  3. Dựng chỉ mục (chuẩn hóa, thang s, f_all) và kiểm tra CSDL")
        print("  4. Tìm kiếm Top 5 video bằng 1 ẢNH")
        print("  5. Tìm kiếm Top 5 video bằng 1 VIDEO")
        print("  6. Kiểm tra CSDL")
        print("  7. Thống kê CSDL")
        print("  8. Thoát")
        choice = input("\nNhập lựa chọn (1-8): ").strip()

        if choice == "1":
            v_path = input("Đường dẫn file video: ").strip()
            label = input("Nhãn lớp (Autumn, Beach, ...): ").strip()
            if os.path.isfile(v_path):
                index_single_video(v_path, label, db)
                print("[i] Nhớ chạy mục 3 để dựng lại chỉ mục.")
            else:
                print(f"[-] File không tồn tại: {v_path}")

        elif choice == "2":
            d_path = input(f"Đường dẫn Dataset (Enter = {config.DATASET_DIR}): ").strip() or config.DATASET_DIR
            if os.path.isdir(d_path):
                index_dataset_folder(d_path, db)
            else:
                print(f"[-] Thư mục không tồn tại: {d_path}")

        elif choice == "3":
            if build_index(db):
                verify_db(db)

        elif choice == "4":
            img_path = input("Đường dẫn ảnh truy vấn (.jpg/.png): ").strip()
            if os.path.isfile(img_path):
                try:
                    print_search_results(search_top_5_by_image(img_path, db))
                except RuntimeError as e:
                    print(f"[-] {e}")
            else:
                print(f"[-] File ảnh không tồn tại: {img_path}")

        elif choice == "5":
            v_path = input("Đường dẫn video truy vấn (.mp4): ").strip()
            if os.path.isfile(v_path):
                try:
                    print_search_results(search_top_5_by_video(v_path, db))
                except RuntimeError as e:
                    print(f"[-] {e}")
            else:
                print(f"[-] File video không tồn tại: {v_path}")

        elif choice == "6":
            verify_db(db)

        elif choice == "7":
            print(f"\n[+] THỐNG KÊ CSDL ({config.MONGO_DB_NAME}):")
            print(f"    -> Số video:    {db.count_videos()}")
            print(f"    -> Số keyframe: {db.count_keyframes()}")
            for c, n in sorted(db.count_by_class().items()):
                print(f"       {c:<16}{n}")

        elif choice == "8":
            print("\nTạm biệt!")
            db.close()
            break
        else:
            print("[-] Lựa chọn không hợp lệ!")


if __name__ == "__main__":
    main()
