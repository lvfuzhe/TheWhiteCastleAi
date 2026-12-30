"""Loopback-only HTTP and NDJSON server, using only the Python standard library."""

import argparse
import ctypes
import json
import os
import shutil
import sys
import tempfile
import traceback
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import experiment
from .bga import Login
from .devices import DEVICES
from .samples import import_archives
from .search import margin_weight
from .storage import DEFAULT_DIR
from .workspace import Workspace

WEB = Path(__file__).resolve().parent.parent / "web"
MEDIA = {
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
}
GET = {
    "experiment",
    "samples",
    "samples/export",
    "training",
    "training/status",
    "catalog",
    "memory",
    "position",
    "policy",
    "configurations",
    "search/archives",
    "bga/login",
}
POST = {
    "experiment/start",
    "experiment/pause",
    "training/import",
    "training/lan/open",
    "training/lan/close",
    "training/start",
    "training/pause",
    "training/resume",
    "training/finish",
    "training/stop",
    "samples",
    "samples/merge",
    "samples/archives",
    "setup",
    "policy/select",
    "position",
    "position/stage",
    "configurations",
    "configurations/load",
    "tree",
    "tree/branch",
    "tree/branch/close-below",
    "tree/placement-filter",
    "tree/roll",
    "search",
    "search/stop",
    "compare",
    "search/archives",
    "search/archives/load",
    "bga/login/remember",
    "bga/login/forget",
    "bga/import",
}


def memory():
    if os.name == "nt":

        class Counters(ctypes.Structure):
            _fields_ = [
                ("size", ctypes.c_uint32),
                ("faults", ctypes.c_uint32),
                ("peak", ctypes.c_size_t),
                ("working", ctypes.c_size_t),
                ("other", ctypes.c_size_t * 6),
            ]

        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        handle = ctypes.c_void_p(ctypes.windll.kernel32.GetCurrentProcess())
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.size):
            return counters.working
        raise OSError("GetProcessMemoryInfo failed")
    if sys.platform.startswith("linux"):
        return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


class Handler(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        # Avoid logging import links, player names and form values.
        if isinstance(code, int) and code >= 500:
            self.log_message("HTTP %d", code)

    def headers_for(self, status, content_type, length=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store" if "json" in content_type else "no-cache")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def respond(self, data, status=200):
        body = b"" if data is None else encode(data)
        self.headers_for(204 if data is None else status, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def static(self, path):
        target = (WEB / (path.lstrip("/") or "index.html")).resolve()
        if not target.is_relative_to(WEB) or not target.is_file() or target.suffix not in MEDIA:
            self.send_error(404)
            return
        with target.open("rb") as f:
            self.headers_for(200, MEDIA[target.suffix], target.stat().st_size)
            shutil.copyfileobj(f, self.wfile)

    def stream(self, frames):
        try:
            with closing(frames):
                first = next(frames)
                self.headers_for(200, "application/x-ndjson; charset=utf-8")
                self.write_frame(first)
                for frame in frames:
                    self.write_frame(frame)
        except BrokenPipeError, ConnectionResetError, ConnectionAbortedError:
            return
        except Exception:  # noqa: BLE001 - a failed stream must release the job and send a final frame
            traceback.print_exc()
            if "first" not in locals():
                self.headers_for(200, "application/x-ndjson; charset=utf-8")
            self.write_frame({"status": "error", "error": "分析中断。详情见本机服务日志。"})

    def write_frame(self, frame):
        self.wfile.write(encode(frame) + b"\n")
        self.wfile.flush()

    def dispatch(self, post):
        host = self.headers.get("Host", "").lower()
        port = self.server.server_port
        hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}
        if port == 80:
            hosts.update(("localhost", "127.0.0.1"))
        if host not in hosts or self.headers.get("Origin", "http://" + host).lower() != "http://" + host:
            self.respond({"error": "仅允许本机同源访问。"}, 403)
            return
        path = urlsplit(self.path).path
        if not post and not path.startswith("/api/"):
            self.static(path)
            return
        op = path.removeprefix("/api/")
        if op not in (POST if post else GET):
            self.respond({"error": "未知接口。"}, 404)
            return
        ws = self.server.workspace
        if op == "samples/export":
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "castle-samples.jsonl.gz"
                ws.samples.export(path)
                with path.open("rb") as stream:
                    self.headers_for(200, "application/gzip", path.stat().st_size)
                    shutil.copyfileobj(stream, self.wfile)
            return
        if op in ("samples/merge", "training/import"):
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 64 * 1024 * 1024:
                self.respond({"error": "请选择不超过 64 MB 的样本包，更大文件可用命令行合并。"}, 413)
                return
            with tempfile.TemporaryDirectory() as folder:
                package = Path(folder) / "import.gz"
                package.write_bytes(self.rfile.read(size))
                if op == "training/import":
                    self.respond(ws.training.upload(package))
                    return
                try:
                    changed = ws.samples.merge([package])
                except ValueError as exc:
                    raise ValueError("样本包不完整或与当前规则不兼容，已撤销本包合并。") from exc
            self.respond({"changed": changed})
            return
        data = None
        if post:
            size = int(self.headers.get("Content-Length", 0))
            if size > 1024 * 1024 or size < 0:
                self.respond({"error": "请求过大。"}, 413)
                return
            data = json.loads(self.rfile.read(size)) if size else {}
            if not isinstance(data, dict):
                raise ValueError("请求应为 JSON 对象。")
        if op.startswith("training/lan/"):
            self.respond(ws.training.network(op.split("/")[-1], data))
        elif op == "experiment":
            self.respond(experiment.status())
        elif op.startswith("experiment/"):
            self.respond(experiment.control(op.split("/")[1]))
        elif op == "samples/archives":
            self.respond({"changed": import_archives(ws.samples, ws.store.root, [])})
        elif op in ("search", "compare"):
            self.stream(ws.start(data, op == "compare"))
        elif op == "memory":
            self.respond({"workingSetBytes": memory()})
        elif op == "bga/import":
            with ws.lock:
                ws.idle(data)
            table, seed, state = self.server.login.read(data)
            with ws.lock:
                ws.idle(data)
                position = ws.replace(state)
            self.respond({"table": table, "seed": seed, "position": position})
        elif op.startswith("bga/login"):
            self.respond(self.server.login.status(op, data))
        else:
            self.respond(ws.handle(op, data))

    def do_GET(self):
        try:
            self.dispatch(self.command == "POST")
        except BrokenPipeError, ConnectionResetError, ConnectionAbortedError:
            return
        except (
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            OverflowError,
            StopIteration,
            json.JSONDecodeError,
            UnicodeError,
        ):
            self.respond({"error": "局面或请求参数不完整，请检查后重试。"}, 400)
        except ValueError as exc:
            self.respond({"error": str(exc)}, 400)
        except Exception:  # noqa: BLE001 - keep internal exceptions out of HTTP responses
            traceback.print_exc()
            self.respond({"error": "本机服务发生错误，请查看日志。"}, 500)

    do_POST = do_GET


class CastleServer(ThreadingHTTPServer):
    def server_close(self):
        super().server_close()
        if hasattr(self, "workspace"):
            self.workspace.training.close()


def create_server(
    port=5077, directory=DEFAULT_DIR, model=None, weight=0.0, training_dir=None, device="auto"
):
    workspace = Workspace(directory, model, weight, training_dir, device)
    server = CastleServer(("127.0.0.1", port), Handler)
    server.workspace = workspace
    server.login = Login()
    return server


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=5077)
    cli.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    cli.add_argument("--model", type=Path, help="initial neural export (defaults to best.json)")
    cli.add_argument("--device", choices=DEVICES, default="auto", help="web search inference device")
    cli.add_argument("--margin-weight", type=margin_weight, default=0.0)
    cli.add_argument(
        "--training-dir", type=Path, help="local training output or existing checkpoint directory"
    )
    args = cli.parse_args()
    with create_server(
        args.port, args.data_dir, args.model, args.margin_weight, args.training_dir, args.device
    ) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
