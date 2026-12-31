"""Opt-in, authenticated sample exchange for trusted private networks."""

import hashlib
import hmac
import ipaddress
import json
import secrets
import socket
import tempfile
import threading
import time
from collections import deque
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .history import read_history, weight_id
from .offline import COURSE_FORMAT, LIMIT, generate, import_package, pending, read_package, verify_source
from .state import check

LEASE_SECONDS = 600
NETWORKS = tuple(
    ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8")
)


def endpoint(address, port):
    ip = ipaddress.IPv4Address(address)
    check(any(ip in net for net in NETWORKS), "请填写局域网 IPv4 地址。")
    check(type(port) is int and 1024 <= port <= 65535, "采样端口须为 1024–65535。")
    return str(ip), port


def addresses():
    try:
        return sorted(
            {
                ip
                for ip in socket.gethostbyname_ex(socket.gethostname())[2]
                if any(ipaddress.IPv4Address(ip) in net for net in NETWORKS[:-1])
            }
        )
    except OSError:
        return []


def signature(key, nonce, route, body):
    return hmac.new(key, f"{nonce}\n{route}\n".encode() + body, hashlib.sha256).hexdigest()


class Exchange(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        hub = self.server.hub
        self.connection.settimeout(30)
        try:
            size = int(self.headers.get("Content-Length", -1))
            if not 0 <= size <= LIMIT or self.path not in ("/claim", "/model", "/renew", "/submit"):
                return self.send_error(400)
            nonce = self.headers.get("X-Nonce", "")
            auth = self.headers.get("X-Signature", "")
            body = self.rfile.read(size)
            if len(body) != size or not hmac.compare_digest(
                auth, signature(hub.key, nonce, self.path, body)
            ):
                return self.send_error(403)
            with hub.training.lock:
                hub.authenticate(nonce)
                result = hub.handle(self.path, body)
            payload = result if isinstance(result, bytes) else json.dumps(result).encode()
            status = 200
        except ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError:
            payload = json.dumps({"error": "任务已过期或数据包与本批采样不匹配，请检查主机状态。"}).encode()
            status = 400
        self.send_response(status)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Signature", signature(hub.key, nonce, str(status), payload))
        self.end_headers()
        self.wfile.write(payload)


class Hub:
    """All state transitions run under the owning Training lock."""

    def __init__(self, training, source, target, simulations, batch=100):
        check(type(batch) is int and 1 <= batch <= 100, "每包须为 1–100 局。")
        self.batch = batch
        self.source = source
        model = training.sources()[source]
        self.training = training
        self.model = model.read_bytes()
        data = json.loads(self.model)
        check(data["version"] == 2, "请选择神经网络模型。")
        self.identity = weight_id(data).hex()
        self.epoch = data["epoch"]
        initial = None if (training.run / "checkpoint.pt").exists() else training.initial
        verify_source(
            {
                "model": self.identity,
                "epoch": self.epoch,
                "alpha": data["weights"].get("priorRemaining", 10000) / 10000,
            },
            training.run,
            initial,
        )
        self.key = secrets.token_bytes(16)
        self.target = target
        self.simulations = simulations
        self.done = 0
        self.trained = 0
        self.inbox = None
        self.follow = "fixed"
        self.backlog = target
        self.halted = False
        self.course_mode = False
        self.course = self.last_course = None
        self.schedule = deque()
        self.started = time.monotonic()
        self.seen = {int(n) for row in read_history(training.run) for n in row.get("importedIds", [])}
        self.seen.update(seed for _, _, seed in pending(training.imports, self.seen))
        self.leases = {}
        self.receipts = {}
        self.nonces = {}
        self.server = None

    def enable_training(self, inbox, follow, backlog, games):
        check(follow in ("fixed", "latest", "best"), "模型分发策略无效。")
        check(
            type(backlog) is int and min(games, self.target) <= backlog <= 1000000,
            "积压上限至少应容纳一轮对局。",
        )
        self.inbox, self.follow, self.backlog = inbox, follow, backlog

    def publish(self, boards, course, epoch):
        """Only the trainer knows the restored curriculum and the outcome of the last round."""
        self.course = {**course, "epoch": epoch}
        reserved = set()
        for board in boards:
            seed = secrets.randbelow(2**63 - 1) + 1
            while seed in self.seen or seed in reserved:
                seed = secrets.randbelow(2**63 - 1) + 1
            reserved.add(seed)
            self.schedule.append([board, seed])

    def saved(self, games, result=None):
        self.last_course = result
        self.trained += games
        if self.follow != "fixed":
            path = self.training.sources()[self.follow]
            raw = path.read_bytes()
            data = json.loads(raw)
            identity = weight_id(data).hex()
            if identity != self.identity:
                self.model, self.identity, self.epoch = raw, identity, data["epoch"]

    def listen(self, address):
        try:
            self.server = ThreadingHTTPServer(address, Exchange)
        except OSError as exc:
            raise ValueError("无法监听采样端口，请检查本机地址和端口占用。") from exc
        self.server.hub = self
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        server, self.server = self.server, None
        if self.inbox is not None:
            self.inbox.cancel_join_thread()
            self.inbox.close()
        if server:
            server.shutdown()
            server.server_close()

    def authenticate(self, nonce):
        now = time.time()
        check(self.server and abs(int(nonce.split(".")[0]) - now) < 120, "请求过期")
        self.nonces = {k: v for k, v in self.nonces.items() if v > now}
        check(nonce not in self.nonces, "重复请求")
        self.nonces[nonce] = now + 240

    def expire(self):
        now = time.monotonic()
        for ticket, lease in list(self.leases.items()):
            if lease["until"] <= now:
                self.schedule.extend(lease.get("schedule", []))
                del self.leases[ticket]

    def status(self):
        self.expire()
        address, port = self.server.server_address
        return {
            "model": self.source,
            "course": self.course,
            "courseMode": self.course_mode,
            "lastCourse": self.last_course,
            "gamesPerMinute": round(60 * self.done / max(1, time.monotonic() - self.started), 2),
            "batch": self.batch,
            "address": address,
            "port": port,
            "token": self.key.hex(),
            "epoch": self.epoch,
            "target": self.target,
            "done": self.done,
            "live": self.inbox is not None,
            "follow": self.follow,
            "backlog": self.backlog,
            "trained": self.trained,
            "simulations": self.simulations,
            "workers": len(self.leases),
            "assigned": sum(v["size"] for v in self.leases.values()),
        }

    def handle(self, route, body):
        self.expire()
        if route == "/model":
            return self.leases[body.decode("ascii")]["model"] if body else self.model
        if route == "/submit":
            ticket = body[:32].decode("ascii")
            raw = body[32:]
            digest = hashlib.sha256(raw).digest()
            if ticket in self.receipts:
                check(self.receipts[ticket] == digest, "重复提交不一致")
                return {"done": self.done, "complete": self.done == self.target}
            lease = self.leases[ticket]
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "games.gz"
                path.write_bytes(raw)
                package = read_package(path)
                check(
                    package["model"] == lease["identity"]
                    and package["epoch"] == lease["epoch"]
                    and package["simulations"] == self.simulations
                    and len(package["games"]) == lease["size"],
                    "采样参数不匹配",
                )
                check((package["format"] == COURSE_FORMAT) == self.course_mode, "采样模式不匹配")
                if self.course_mode:
                    actual = [[g.get("board", 0), g["seed"]] for g in package["games"]]
                    check(
                        package["courseEpoch"] == lease["courseEpoch"] and actual == lease["schedule"],
                        "课程轮次或盘面不匹配",
                    )
                training = self.training
                import_package(path, training.imports, training.run, training.initial)
            stored = training.imports / (digest.hex() + ".gz")
            entries = []
            for index, game in enumerate(package["games"]):
                seed = game["seed"]
                if seed not in self.seen:
                    self.seen.add(seed)
                    entries.append((stored, index, seed))
            if entries and self.inbox is not None:
                self.inbox.put(entries)
            self.done += len(entries)
            self.receipts[ticket] = digest
            del self.leases[ticket]
            return {"done": self.done, "complete": self.done == self.target}
        client = body.decode("ascii")
        check(len(client) == 32, "无效任务编号")
        if route == "/renew":
            self.leases[client]["until"] = time.monotonic() + LEASE_SECONDS
            return {}
        for ticket, lease in self.leases.items():
            if lease["client"] == client:
                return self.assignment(ticket, lease)
        limit = min(self.target, self.trained + self.backlog)
        left = limit - self.done - sum(v["size"] for v in self.leases.values())
        if self.course_mode:
            left = min(left, len(self.schedule))
        if self.halted:
            return {"complete": True}
        if left == 0:
            return {"complete": self.done == self.target}
        ticket = secrets.token_hex(16)
        size = min(left, self.batch)
        lease = self.leases[ticket] = {
            "client": client,
            "size": size,
            "until": time.monotonic() + LEASE_SECONDS,
            "model": self.model,
            "identity": self.identity,
            "epoch": self.epoch,
        }
        if self.course_mode:
            lease.update(
                schedule=[self.schedule.popleft() for _ in range(size)],
                courseEpoch=self.course["epoch"],
                course=self.course,
            )
        return self.assignment(ticket, lease)

    def assignment(self, ticket, lease):
        return {
            **({k: lease[k] for k in ("course", "courseEpoch", "schedule")} if self.course_mode else {}),
            "ticket": ticket,
            "games": lease["size"],
            "simulations": self.simulations,
            "identity": lease["identity"],
            "epoch": lease["epoch"],
        }


def connection(address, port, token):
    address, port = endpoint(address, port)
    check(
        isinstance(token, str) and len(token) == 32 and len(bytes.fromhex(token)) == 16,
        "请填写主机显示的 32 位配对码。",
    )
    return {"address": address, "port": port, "token": token}


def request(address, port, token, route, body=b""):
    key = bytes.fromhex(token)
    nonce = f"{int(time.time())}.{secrets.token_hex(16)}"
    conn = HTTPConnection(address, port, timeout=60)
    try:
        conn.request(
            "POST", route, body, {"X-Nonce": nonce, "X-Signature": signature(key, nonce, route, body)}
        )
        response = conn.getresponse()
        check(response.status != 403, "配对码错误或主机已重新发布任务。")
        raw = response.read(LIMIT + 1)
        check(
            len(raw) <= LIMIT
            and hmac.compare_digest(
                response.getheader("X-Signature", ""), signature(key, nonce, str(response.status), raw)
            ),
            "主机响应校验失败。",
        )
        if response.status != 200:
            raise ValueError(json.loads(raw)["error"])
        return raw if route == "/model" else json.loads(raw)
    finally:
        conn.close()


def collect(remote, workers, output, progress, check_stop):
    client = secrets.token_hex(16).encode()

    def call(route, body=b""):
        for attempt in range(4):
            check_stop()
            try:
                return request(**remote, route=route, body=body)
            except (HTTPException, OSError) as exc:
                if attempt == 3:
                    raise ValueError("连接主机失败，请检查地址、端口和防火墙。") from exc
                time.sleep(2)

    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "model.json"
        version = None
        count = 0
        while True:
            task = call("/claim", client)
            if task.get("complete"):
                return
            if "ticket" not in task:
                for _ in range(5):
                    check_stop()
                    time.sleep(1)
                continue
            ticket = task["ticket"].encode()
            epoch = task["epoch"]
            if version != (task["identity"], epoch):
                raw = call("/model", ticket)
                data = json.loads(raw)
                check(
                    weight_id(data).hex() == task["identity"] and data["epoch"] == epoch,
                    "分发权重与任务不匹配。",
                )
                model.write_bytes(raw)
                version = (task["identity"], epoch)
            renewed = time.monotonic()

            course = task.get("course")

            def report(ticket=ticket, count=count, course=course, **frame):
                nonlocal renewed
                if time.monotonic() - renewed > 30:
                    call("/renew", ticket)
                    renewed = time.monotonic()
                progress(**dict(frame, stage="generate", totalGames=count + frame["done"], course=course))

            path = generate(
                model,
                output,
                task["games"],
                workers,
                task["simulations"],
                report,
                check_stop,
                schedule=task.get("schedule"),
                course_epoch=task.get("courseEpoch"),
            )
            receipt = call("/submit", ticket + path.read_bytes())
            count += task["games"]
            progress(stage="uploaded", epoch=epoch, round=1, done=count, totalGames=count, target=count)
            if receipt["complete"]:
                return
