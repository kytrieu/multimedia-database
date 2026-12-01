"""Local web interface for searching indexed videos with an uploaded image."""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import sys
import tempfile
import uuid
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
from pymongo.errors import PyMongoError

from database_manager import MongoDatabaseManager
from search_engine import get_index, search_top_5_by_image


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "index.html"


def configure_console_encoding():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


class SearchHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, db_manager):
        self.db_manager = db_manager
        self.media_files = {}
        super().__init__(address, SearchRequestHandler)


class SearchRequestHandler(BaseHTTPRequestHandler):
    server: SearchHTTPServer

    def do_GET(self):
        request = urlsplit(self.path)
        if request.path == "/":
            try:
                body = TEMPLATE_PATH.read_bytes()
            except OSError as exc:
                self.send_error(500, f"Không đọc được giao diện web: {exc}")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if request.path == "/api/media":
            token = parse_qs(request.query).get("token", [""])[0]
            media_path = self.server.media_files.get(token)
            if media_path is None:
                self.send_error(404, "Tệp kết quả không tồn tại hoặc phiên tìm kiếm đã hết hạn.")
                return
            self._send_media_file(media_path)
            return

        self.send_error(404)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/search":
            self.send_error(404)
            return

        try:
            filename, image_bytes = self._read_uploaded_image()
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            self._send_json(400, {"error": "Tệp tải lên không phải ảnh hợp lệ."})
            return

        suffix = Path(filename.replace("\\", "/")).suffix.lower()
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary_file:
                temporary_file.write(image_bytes)
                temporary_path = temporary_file.name

            results = search_top_5_by_image(
                temporary_path, self.server.db_manager, include_breakdown=True
            )
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return
        except (RuntimeError, PyMongoError, OSError) as exc:
            self._send_json(503, {"error": f"Không thể tìm kiếm lúc này: {exc}"})
            return
        finally:
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except FileNotFoundError:
                    pass

        media_files = {}
        response_results = []
        for rank, result in enumerate(results, start=1):
            video_token = uuid.uuid4().hex
            keyframe_token = uuid.uuid4().hex
            media_files[video_token] = Path(result["video_path"])
            media_files[keyframe_token] = Path(result["best_keyframe_path"])
            response_results.append({
                "rank": rank,
                "file_name": result["file_name"],
                "class_label": result["class_label"],
                "similarity": result["similarity"],
                "distance": result["distance"],
                "feature_breakdown": result["feature_breakdown"],
                "best_keyframe_time": result["best_keyframe_time"],
                "video_url": f"/api/media?token={video_token}",
                "keyframe_url": f"/api/media?token={keyframe_token}",
            })

        self.server.media_files = media_files
        self._send_json(200, {
            "query_name": Path(filename.replace("\\", "/")).name,
            "results": response_results,
        })

    def _read_uploaded_image(self):
        content_type = self.headers.get("Content-Type", "")
        if not content_type.lower().startswith("multipart/form-data;"):
            raise ValueError("Yêu cầu tải ảnh bằng biểu mẫu multipart/form-data.")

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Kích thước yêu cầu không hợp lệ.") from exc
        if content_length <= 0 or content_length > MAX_UPLOAD_BYTES + 64 * 1024:
            raise ValueError("Ảnh tải lên phải nhỏ hơn 10 MB.")

        body = self.rfile.read(content_length)
        if len(body) != content_length:
            raise ValueError("Dữ liệu tải lên không đầy đủ.")

        message_headers = (
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n"
        ).encode("latin-1")
        message = BytesParser(policy=policy.default).parsebytes(message_headers + body)
        if not message.is_multipart():
            raise ValueError("Không đọc được dữ liệu ảnh tải lên.")

        for part in message.iter_parts():
            if part.get_content_disposition() != "form-data":
                continue
            if part.get_param("name", header="content-disposition") != "image":
                continue

            filename = part.get_filename() or ""
            suffix = Path(filename.replace("\\", "/")).suffix.lower()
            image_bytes = part.get_payload(decode=True)
            if suffix not in ALLOWED_IMAGE_EXTENSIONS:
                raise ValueError("Định dạng ảnh hỗ trợ: JPG, PNG, BMP hoặc WebP.")
            if not image_bytes:
                raise ValueError("Tệp ảnh rỗng.")
            if len(image_bytes) > MAX_UPLOAD_BYTES:
                raise ValueError("Ảnh tải lên phải nhỏ hơn 10 MB.")
            return filename, image_bytes

        raise ValueError("Vui lòng chọn một ảnh trước khi tìm kiếm.")

    def _send_json(self, status, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_media_file(self, path):
        if not path.is_file():
            self.send_error(404, "Không tìm thấy video hoặc keyframe trên máy chủ.")
            return

        file_size = path.stat().st_size
        start, end = 0, file_size - 1
        range_header = self.headers.get("Range")
        if range_header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if not match or (not match.group(1) and not match.group(2)):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.end_headers()
                return

            if match.group(1):
                start = int(match.group(1))
                end = int(match.group(2)) if match.group(2) else end
            else:
                suffix_length = int(match.group(2))
                start = max(file_size - suffix_length, 0)
            if start >= file_size or end < start:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.end_headers()
                return
            end = min(end, file_size - 1)

        status = 206 if range_header else 200
        content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("X-Content-Type-Options", "nosniff")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.end_headers()

        with path.open("rb") as media_file:
            media_file.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = media_file.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)


def main():
    configure_console_encoding()
    parser = argparse.ArgumentParser(description="Tìm video bằng ảnh trên localhost.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    db_manager = MongoDatabaseManager()
    server = None
    try:
        ok, message = db_manager.check_connection()
        if not ok:
            raise SystemExit(message)
        get_index(db_manager)
        server = SearchHTTPServer((args.host, args.port), db_manager)
        print(f"[+] {message}")
        print(f"[+] Mở trình duyệt tại http://{args.host}:{args.port}")
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[+] Đang dừng máy chủ...")
    finally:
        if server is not None:
            server.server_close()
        db_manager.close()


if __name__ == "__main__":
    main()
