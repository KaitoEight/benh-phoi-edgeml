#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chạy Web Demo Chẩn đoán Viêm phổi TinyML / EdgeML trên máy cục bộ
Mở trình duyệt tự động tại http://localhost:8082
"""

import http.server
import os
import sys
import webbrowser

PORT = 8082
WASM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wasm_library')

class CustomHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WASM_DIR, **kwargs)

    extensions_map = {
        '.html': 'text/html; charset=utf-8',
        '.png': 'image/png',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.svg': 'image/svg+xml',
        '.css': 'text/css; charset=utf-8',
        '.js': 'application/javascript; charset=utf-8',
        '.wasm': 'application/wasm',
        '': 'application/octet-stream',
    }

    def end_headers(self):
        # Enable CORS and disable aggressive caching for development
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
        super().end_headers()

if __name__ == '__main__':
    if sys.platform == 'win32':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass

    server_address = ("", PORT)
    httpd = http.server.ThreadingHTTPServer(server_address, CustomHandler)

    print("=" * 65)
    print("   MAY CHU EDGEML X-RAY LAB (MULTI-THREADED THREADING SERVER)")
    print("=" * 65)
    print(f" * Thu muc web phuc vu : {WASM_DIR}")
    print(f" * Dia chi truy cap    : http://localhost:{PORT}")
    print(" * Nhan Ctrl + C de dung may chu.")
    print("=" * 65)

    # Tu dong mo trinh duyet
    webbrowser.open(f"http://localhost:{PORT}")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[!] Da dung may chu.")
        httpd.server_close()
