#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chạy Web Application PulmoLab EdgeML v2.0 (MobileNetV2 80.25% & WASM Baseline)
Tự động mở trình duyệt tại: http://localhost:8091
"""

import http.server
import os
import sys
import webbrowser

PORT = 8091
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIST = os.path.join(BASE_DIR, 'sites', 'pulmolab-web', 'dist')

class PulmoLabHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIST, **kwargs)

    extensions_map = {
        '.html': 'text/html; charset=utf-8',
        '.png': 'image/png',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.webp': 'image/webp',
        '.svg': 'image/svg+xml',
        '.css': 'text/css; charset=utf-8',
        '.js': 'application/javascript; charset=utf-8',
        '.wasm': 'application/wasm',
        '.tflite': 'application/octet-stream',
        '.json': 'application/json; charset=utf-8',
        '.txt': 'text/plain; charset=utf-8',
        '': 'application/octet-stream',
    }

    def end_headers(self):
        # Enable CORS and standard web headers
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
        super().end_headers()

if __name__ == '__main__':
    if sys.platform == 'win32':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    if not os.path.exists(WEB_DIST):
        print(f"[!] Lỗi: Không tìm thấy thư mục web tại {WEB_DIST}")
        sys.exit(1)

    server_address = ("", PORT)
    httpd = http.server.ThreadingHTTPServer(server_address, PulmoLabHandler)

    print("=" * 70)
    print("   PULMOLAB EDGEML - HỆ THỐNG PHÂN TÍCH X-QUANG PHỔI TRÊN WEB")
    print("   Phiên bản mô hình: MobileNetV2 (80.25% Test Accuracy) & WASM")
    print("=" * 70)
    print(f" * Thư mục tệp web   : {WEB_DIST}")
    print(f" * Địa chỉ truy cập  : http://localhost:{PORT}")
    print(" * Quyền riêng tư    : Suy luận trực tiếp trên trình duyệt WebAssembly")
    print(" * Nhấn Ctrl + C để dừng máy chủ.")
    print("=" * 70)

    # Tự động mở trình duyệt
    try:
        webbrowser.open(f"http://localhost:{PORT}")
    except Exception:
        pass

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[!] Đã dừng máy chủ web PulmoLab.")
        httpd.server_close()
