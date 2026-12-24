"""Lightweight built-in HTTP MJPEG server for viewing the live dashboard in a browser."""

from __future__ import annotations

from http import server
import threading
import time

import cv2
import numpy as np

_INDEX_HTML = b"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AI Hand &amp; Face Dashboard</title>
<style>
  body { margin: 0; background: #12141a; color: #e6ecf5; font-family: sans-serif; text-align: center; }
  header { padding: 10px; background: #1c202a; border-bottom: 1px solid #373c48; }
  img { max-width: 100vw; max-height: calc(100vh - 52px); margin-top: 6px; border: 1px solid #373c48; }
</style>
</head>
<body>
  <header><strong>AI Hand &amp; Face Tracking Dashboard (Live MJPEG)</strong></header>
  <img src="/stream.mjpg" alt="Live dashboard stream">
</body>
</html>
"""


class MJPEGStreamServer:
    """Serve live OpenCV BGR frames over HTTP as an MJPEG stream (stdlib only)."""

    def __init__(self, host: str = "0.0.0.0", port: int = 8080, jpeg_quality: int = 80) -> None:
        self.host = host
        self.port = port
        self.jpeg_quality = jpeg_quality
        self._lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._stopped = threading.Event()
        parent = self

        class Handler(server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(_INDEX_HTML)))
                    self.end_headers()
                    self.wfile.write(_INDEX_HTML)
                    return

                if self.path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header(
                        "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                    )
                    self.end_headers()
                    try:
                        while not parent._stopped.is_set():
                            with parent._lock:
                                frame_bytes = parent._latest_jpeg
                            if frame_bytes is None:
                                time.sleep(0.03)
                                continue
                            self.wfile.write(b"--frame\r\n")
                            self.send_header("Content-Type", "image/jpeg")
                            self.send_header("Content-Length", str(len(frame_bytes)))
                            self.end_headers()
                            self.wfile.write(frame_bytes)
                            self.wfile.write(b"\r\n")
                            time.sleep(0.03)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    return

                self.send_error(404)

        self._httpd = server.ThreadingHTTPServer((host, port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def publish(self, frame_bgr: np.ndarray) -> None:
        ok, encoded = cv2.imencode(
            ".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        )
        if not ok:
            return
        with self._lock:
            self._latest_jpeg = encoded.tobytes()

    def close(self) -> None:
        self._stopped.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=1.0)
