"""Simple MJPEG camera dashboard for monitoring DSRL training.
Uses multiprocessing for HTTP server to avoid GIL blocking."""
import json as _json
import multiprocessing
import os
import threading
import time

import cv2
import numpy as np


_DASHBOARD_HTML = """<!DOCTYPE html><html><head><title>DSRL DP Franka</title>
<style>
body{background:#1a1a1a;color:#eee;font-family:monospace;margin:20px;text-align:center}
h1{color:#4fc3f7}
img{border:2px solid #333;border-radius:4px}
.status{margin:5px;padding:5px 15px;border-radius:4px;display:inline-block;font-size:14px}
</style></head><body>
<h1>DSRL + Diffusion Policy</h1>
<img src="/stream" width="1280"><br>
<p>Scene (ZED) | Right Wrist</p>
<div id="status" class="status" style="background:#555">Connecting...</div>
<script>
async function poll(){
  try{
    const r=await fetch('/state');
    const d=await r.json();
    const el=document.getElementById('status');
    el.textContent=d.connected?('Episode '+d.episode+' | Step '+d.step):'Waiting...';
    el.style.background=d.connected?'#2a5':'#b80';
  }catch(e){}
}
setInterval(poll,1000);
</script></body></html>"""

JPEG_PATH = "/tmp/dsrl_dashboard_frame.jpg"
STATE_PATH = "/tmp/dsrl_dashboard_state.json"


def _run_http_server(port):
    """Runs in a separate process — reads JPEG/state from disk."""
    from http.server import HTTPServer, BaseHTTPRequestHandler

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(_DASHBOARD_HTML.encode())
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        try:
                            with open(JPEG_PATH, "rb") as f:
                                jpeg = f.read()
                            if jpeg:
                                self.wfile.write(
                                    b"--frame\r\n"
                                    b"Content-Type: image/jpeg\r\n\r\n"
                                    + jpeg + b"\r\n"
                                )
                        except FileNotFoundError:
                            pass
                        time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            elif self.path == "/snapshot":
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.end_headers()
                try:
                    with open(JPEG_PATH, "rb") as f:
                        self.wfile.write(f.read())
                except FileNotFoundError:
                    pass
            elif self.path == "/state":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                try:
                    with open(STATE_PATH, "r") as f:
                        self.wfile.write(f.read().encode())
                except FileNotFoundError:
                    self.wfile.write(b'{"connected": false}')
            else:
                self.send_response(404)
                self.end_headers()

    HTTPServer(("0.0.0.0", port), Handler).serve_forever()


class CameraDashboard:
    def __init__(self, env, port=8080):
        self._env = env
        self._running = True
        # Image update thread (writes to disk)
        threading.Thread(target=self._update_loop, daemon=True).start()
        # HTTP server in separate process (reads from disk)
        self._server_proc = multiprocessing.Process(
            target=_run_http_server, args=(port,), daemon=True)
        self._server_proc.start()
        print(f"  Dashboard: http://0.0.0.0:{port}")

    def _update_loop(self):
        while self._running:
            try:
                frames = self._env._cameras.get_frames()
                imgs = []
                for name in ["zed", "rs_wrist_right"]:
                    img = frames.get(name)
                    if img is not None:
                        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                        img_bgr = cv2.resize(img_bgr, (640, 480))
                        cv2.putText(img_bgr, name, (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    else:
                        img_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
                    imgs.append(img_bgr)
                tiled = np.hstack(imgs)
                _, jpeg = cv2.imencode(".jpg", tiled, [cv2.IMWRITE_JPEG_QUALITY, 70])
                # Atomic write to disk
                with open(JPEG_PATH + ".tmp", "wb") as f:
                    f.write(jpeg.tobytes())
                os.replace(JPEG_PATH + ".tmp", JPEG_PATH)
                # Write state
                state = self._env._robot_sub.get()
                state_json = _json.dumps({
                    "connected": state is not None,
                    "episode": self._env._episode_count,
                    "step": self._env._step_count,
                })
                with open(STATE_PATH, "w") as f:
                    f.write(state_json)
            except Exception:
                pass
            time.sleep(0.1)
