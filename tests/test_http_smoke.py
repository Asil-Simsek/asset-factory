"""Real local server smoke test. DEMO backend only; never downloads weights."""
from __future__ import annotations

import io
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image


def test_real_http_server_demo_queue_and_restart(tmp_path):
    root = Path(__file__).resolve().parents[1]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    token = ""

    def request(path, body=None):
        headers = {"X-Factory-Token": token}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        req = Request(base + path, data=data, headers=headers)
        try:
            with urlopen(req, timeout=5) as response:
                payload = response.read()
                return response.status, payload
        except HTTPError as exc:
            return exc.code, exc.read()

    def start(log):
        process = subprocess.Popen(
            [sys.executable, "-m", "asset_factory", "serve", "--backend", "demo",
             "--data-dir", str(tmp_path / "data"), "--port", str(port)],
            cwd=root, stdout=log, stderr=log,
        )
        for _ in range(120):
            if process.poll() is not None:
                raise AssertionError("Server exited during startup")
            try:
                if request("/api/health")[0] == 200:
                    return process
            except (URLError, TimeoutError):
                pass
            time.sleep(.1)
        process.kill()
        process.wait()
        raise AssertionError("Server startup timeout")

    def stop(process):
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    with (tmp_path / "server.log").open("w") as log:
        process = start(log)
        try:
            token = json.loads(request("/api/session")[1])["token"]
            code, payload = request("/api/jobs", {"resolution": 768})
            assert code == 202
            job_id = json.loads(payload)["job_id"]
            for _ in range(120):
                job = json.loads(request(f"/api/jobs/{job_id}")[1])
                if job["status"] not in {"queued", "running"}:
                    break
                time.sleep(.1)
            assert job["status"] == "ready_for_review", job
            code, png = request(f"/api/jobs/{job_id}/image/256")
            assert code == 200
            with Image.open(io.BytesIO(png)) as image:
                assert image.size == (256, 256) and image.mode == "RGBA"
            assert request(f"/api/jobs/{job_id}/export")[0] == 409
            body = {"decision": "approved", "reviewer": "HTTP test", "technical_checked": True, "rights_checked": True}
            assert request(f"/api/jobs/{job_id}/review", body)[0] == 409
            body["decision"] = "rejected"
            assert request(f"/api/jobs/{job_id}/review", body)[0] == 200
        finally:
            stop(process)
        process = start(log)
        try:
            persisted = json.loads(request(f"/api/jobs/{job_id}")[1])
            assert persisted["status"] == "rejected"
            assert persisted["review"]["reviewer"] == "HTTP test"
        finally:
            stop(process)
