"""
main.py
Điểm khởi chạy chương trình chính (Entrypoint).
Cung cấp giao diện menu console để:
1. Nạp 1 file video cụ thể vào MongoDB
2. Nạp toàn bộ thư mục Dataset 17 lớp vào MongoDB
3. Tìm kiếm Top 5 video bằng 1 ảnh đầu vào (Mục 4 Đề bài)
4. Tìm kiếm Top 5 video bằng 1 video đầu vào
5. Thống kê CSDL MongoDB
"""
import os
import sys
import config
from database_manager import MongoDatabaseManager
from video_indexer import index_single_video, index_dataset_folder
from search_engine import search_top_5_by_image, search_top_5_by_video



def print_search_results(results):
    """In kết quả tìm kiếm Top 5 video dạng bảng"""
    if not results:
        print("[-] Không tìm thấy kết quả nào.")
        return
    print()
    print("=" * 80)
    print(f"{'HẠNG':<6}{'TÊN VIDEO':<35}{'NHÃN LỚP':<18}{'ĐỘ TƯƠNG ĐỒNG':<12}")
    print("=" * 80)
    for rank, res in enumerate(results, start=1):
        v_name = os.path.basename(res['video_path'])
        sim_pct = f"{res['similarity'] * 100:.2f}%"
        print(f"{rank:<6}{v_name:<35}{res['class_label']:<18}{sim_pct:<12}")
        print(f"       -> Keyframe khớp nhất: {os.path.basename(res['best_keyframe_path'])}")
    print("=" * 80)


def main():
    # Kết nối MongoDB
    db = MongoDatabaseManager()
    ok, msg = db.check_connection()
    if not ok:
        print(f"\n[!] LỖI: {msg}")
        print("[!] Vui lòng khởi động MongoDB trước khi chạy chương trình.")
        print("[!] Trên Windows: Mở MongoDB Compass hoặc chạy lệnh 'mongod' trong CMD.")
        sys.exit(1)
    print(f"[+] {msg}")

    while True:
        print("\n--- CHỌN CHỨC NĂNG ---")
        print("  1. Nạp một file video cụ thể vào MongoDB")
        print("  2. Nạp toàn bộ Dataset 17 lớp vào MongoDB")
        print("  3. Tìm kiếm Top 5 video bằng 1 ẢNH đầu vào (Mục 4 Đề bài)")
        print("  4. Tìm kiếm Top 5 video bằng 1 VIDEO đầu vào")
        print("  5. Thống kê CSDL MongoDB")
        print("  6. Thoát")

        choice = input("\nNhập lựa chọn (1-6): ").strip()

        if choice == "1":
            v_path = input("Nhập đường dẫn file video (.mp4): ").strip()
            label = input("Nhập nhãn lớp (Autumn, Beach, Mountain...): ").strip()
            if os.path.isfile(v_path):
                index_single_video(v_path, label, db)
            else:
                print(f"[-] File không tồn tại: {v_path}")

        elif choice == "2":
            d_path = input(f"Nhập đường dẫn Dataset (Enter = {config.DATASET_DIR}): ").strip()
            if not d_path:
                d_path = config.DATASET_DIR
            if os.path.isdir(d_path):
                index_dataset_folder(d_path, db)
            else:
                print(f"[-] Thư mục không tồn tại: {d_path}")

        elif choice == "3":
            img_path = input("Nhập đường dẫn file ảnh truy vấn (.jpg/.png): ").strip()
            if os.path.isfile(img_path):
                print(f"\n[+] Đang tìm kiếm Top 5 video cho ảnh: {img_path}...")
                results = search_top_5_by_image(img_path, db, top_k=5, use_weighted=True)
                print_search_results(results)
            else:
                print(f"[-] File ảnh không tồn tại: {img_path}")

        elif choice == "4":
            v_path = input("Nhập đường dẫn video truy vấn (.mp4): ").strip()
            if os.path.isfile(v_path):
                print(f"\n[+] Đang tìm kiếm Top 5 video tương đồng cho video: {v_path}...")
                results = search_top_5_by_video(v_path, db, top_k=5, use_weighted=True)
                print_search_results(results)
            else:
                print(f"[-] File video không tồn tại: {v_path}")

        elif choice == "5":
            n_videos = db.count_videos()
            n_kf = db.count_keyframes()
            print(f"\n[+] THỐNG KÊ CSDL MongoDB ({config.MONGO_DB_NAME}):")
            print(f"    -> Tổng số video đã nạp:     {n_videos}")
            print(f"    -> Tổng số keyframe đã trích: {n_kf}")

        elif choice == "6":
            print("\nTạm biệt!")
            db.close()
            break
        else:
            print("[-] Lựa chọn không hợp lệ!")


if __name__ == "__main__":
    main()
