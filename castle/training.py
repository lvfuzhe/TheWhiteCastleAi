"""Server-owned self-play job. PyTorch and its workers live in a separate process."""

import importlib.util
import multiprocessing
import signal
import threading
import time
import traceback
from functools import partial
from uuid import uuid4

from . import lan
from .devices import DEVICES, available
from .history import model_version, read_history
from .offline import generate, import_package, pending
from .presets import TEN_K
from .state import check

RUN, PAUSE, FINISH, STOP = range(4)
# CLI flag, default, minimum and maximum for browser submissions.
PARAMETERS = {
    "device": ("--device", "auto", None, None),
    "inferenceDevice": ("--inference-device", "auto", None, None),
    "epochs": ("--epochs", 20, 1, 500),
    "targetGames": ("--target-games", 10000, 1, 1000000),
    "games": ("--games", TEN_K["games"], 1, 10000),
    "simulations": ("--simulations", 96, 1, 4096),
    "workers": ("--workers", TEN_K["workers"], 1, 32),
    "boardSeed": ("--board-seed", 0, 0, 2**30 - 1),
    "boardLimit": ("--board-limit", 3000, 0, 1000000),
    "boardCount": ("--board-count", 1, 1, 1000),
    "evalGames": ("--eval-games", 32, 1, 1000),
    "batchSize": ("--batch-size", TEN_K["batch_size"], 1, 2048),
    "capacity": ("--capacity", 131072, 1, 262144),
    "updates": ("--updates", TEN_K["updates"], 0, 10000),
    "lr": ("--lr", 0.000025, 0, 0.1),
    "saveEvery": ("--save-every", 5, 0, 10000),
}


def validate(settings):
    check(isinstance(settings, dict) and settings.keys() <= PARAMETERS.keys(), "训练参数无效。")
    for key, value in settings.items():
        _, _, low, high = PARAMETERS[key]
        if key in ("device", "inferenceDevice"):
            check(value in DEVICES, "请选择有效的训练或推理设备。")
        elif key == "lr":
            check(
                value is None or (type(value) in (int, float) and low < value <= high),
                "学习率须大于 0 且不超过 0.1。",
            )
        else:
            check(type(value) is int and low <= value <= high, f"{key} 须为 {low}–{high} 的整数。")


class Stopped(Exception):
    pass


def check_stop(command):
    if command.value == STOP:
        raise Stopped


def worker(argv, connection, command):
    # The web server forwards shutdown through the same cooperative stop as the button.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    def progress(**frame):
        connection.send(("progress", frame))
        if command.value == PAUSE:
            connection.send(("paused", None))
            while command.value == PAUSE:
                time.sleep(0.1)
        if command.value == STOP or (command.value == FINISH and frame["stage"] in ("saved", "waiting")):
            raise Stopped

    try:
        import torch

        from .selfplay import parse_args, train

        torch.set_num_threads(1)
        check_stop(command)
        if isinstance(argv, dict) and "remote" in argv:
            lan.collect(**argv, progress=progress, check_stop=partial(check_stop, command))
        elif isinstance(argv, dict) and "inbox" in argv:
            args = parse_args(argv["options"])
            args.inbox = argv["inbox"]
            train(args, progress, partial(check_stop, command))
        elif isinstance(argv, dict):
            generate(**argv, progress=progress, check_stop=partial(check_stop, command))
        else:
            train(parse_args(argv), progress, partial(check_stop, command))
        connection.send(("completed", None))
    except Stopped:
        connection.send(("stopped", None))
    except Exception as exc:  # noqa: BLE001 - report all worker failures to the server
        traceback.print_exc()
        connection.send(("failed", str(exc)[:300] or "训练异常，请查看服务日志。"))
    finally:
        connection.close()


class Training:
    def __init__(self, run, initial, data_dir):
        self.run = run
        self.initial = initial
        self.imports = data_dir / "imports" / run.name
        self.exports = data_dir / "exports"
        self.mode = "local"
        self.hub = None
        self.addresses = lan.addresses()
        self.lock = threading.RLock()
        self.state = "idle"
        self.job_id = None
        self.monitor = None
        self.settings = None
        self.progress = None
        self.error = None
        self.closing = False

    @staticmethod
    def defaults():
        return {key: spec[1] for key, spec in PARAMETERS.items()}

    def sources(self):
        paths = {
            "latest": self.run / "latest.json",
            "best": self.run / "best.json",
            "initial": self.initial,
        }
        return {key: path for key, path in paths.items() if path.is_file()}

    def available_games(self, rows):
        used = {int(n) for row in rows for n in row.get("importedIds", [])}
        return sum(1 for _ in pending(self.imports, used))

    def network(self, action, data):
        with self.lock:
            if action == "close":
                check(not self.monitor, "请先停止联机训练。")
                if self.hub:
                    self.hub.close()
                    self.hub = None
                return self.status()
            check(not self.closing and not self.monitor and not self.hub, "请先结束当前任务。")
            model = self.sources().get(data.get("model"))
            check(model is not None, "请选择分发模型。")
            validate({"targetGames": data["targetGames"], "simulations": data["simulations"]})
            address = lan.endpoint(data["address"], data["port"])
            hub = lan.Hub(
                self, data["model"], data["targetGames"], data["simulations"], data.get("batch", 100)
            )
            live = data.get("live", False)
            check(type(live) is bool, "请指定采样模式。")
            if live:
                options = data["settings"]
                validate(options)
                options = options | {"targetGames": hub.target, "simulations": hub.simulations}
                hub.course_mode = bool(options.get("boardSeed"))
                if hub.course_mode:
                    hub.batch = min(hub.batch, 20)
                hub.enable_training(
                    multiprocessing.get_context("spawn").Queue(),
                    data.get("follow", "latest" if hub.course_mode else "best"),
                    data.get("backlog", 2000),
                    options.get("games", PARAMETERS["games"][1]),
                )
            hub.listen(address)
            self.hub = hub
            if live:
                try:
                    return self.start(
                        {"mode": "offline", "resume": data["resume"], "settings": options}, hub
                    )
                except Exception:
                    hub.close()
                    self.hub = None
                    raise
            return self.status()

    def upload(self, path):
        with self.lock:
            check(self.hub is None and not self.closing and self.monitor is None, "任务运行时请勿导入。")
            rows = read_history(self.run)
            before = self.available_games(rows)
            initial = None if (self.run / "checkpoint.pt").is_file() else self.initial
            epoch = import_package(path, self.imports, self.run, initial)
            after = self.available_games(rows)
            return {"added": after - before, "available": after, "epoch": epoch}

    def status(self):
        with self.lock:
            checkpoint = (self.run / "checkpoint.pt").is_file()
            reason = None
            initial_epoch, version = (None, None) if checkpoint else model_version(self.initial)
            if not all(importlib.util.find_spec(lib) for lib in ("torch", "numpy")):
                reason = "训练需要 PyTorch 和 NumPy，请安装 requirements-train.txt 中的依赖并重启服务。"
            elif not checkpoint and self.monitor is None:
                if version is None:
                    reason = "缺少用于初始化训练的神经网络权重。"
                elif self.run.exists() and any(p.name != ".training.lock" for p in self.run.iterdir()):
                    reason = "训练目录非空且缺少检查点，请通过 --training-dir 指定空目录或已有训练目录。"
            rows = read_history(self.run) if checkpoint and self.monitor is None else []
            last = rows[-1] if rows else {}
            return {
                "mode": self.mode,
                "lan": self.hub.status() if self.hub else None,
                "addresses": self.addresses,
                "offlineGames": self.available_games(rows) if self.monitor is None else None,
                "models": list(self.sources()),
                "exports": str(self.exports),
                "devices": available(),
                "id": self.job_id,
                "state": self.state,
                "active": self.monitor is not None,
                "settings": self.settings or (self.defaults() | last.get("course", {}).get("settings", {})),
                "progress": self.progress,
                "error": self.error,
                "unavailable": reason,
                "directory": self.run.name,
                "checkpoint": checkpoint,
                "initialEpoch": initial_epoch,
                "savedEpoch": last.get("epoch"),
                "totalGames": last.get("totalGames"),
            }

    def start(self, data, hub=None):
        with self.lock:
            check(not self.closing and self.monitor is None, "已有训练任务正在运行。")
            check(self.hub is hub, "请先结束局域网采样，再开始合并训练。")
            current = self.status()
            check(not current["unavailable"], current["unavailable"])
            check(data.get("resume") is current["checkpoint"], "检查点已变化，请刷新后重试。")
            validate(data["settings"])
            settings = self.defaults() | data["settings"]
            check(not {"epochs", "targetGames"} <= data["settings"].keys(), "轮数与追加局数只能指定一项。")
            if "targetGames" in data["settings"]:
                settings["epochs"] = (settings["targetGames"] - 1) // settings["games"] + 1
            else:
                # Clients without a goal retain their original one-round default.
                settings["epochs"] = data["settings"].get("epochs", 1)
                settings["targetGames"] = settings["games"] * settings["epochs"]
            argv = ["--preset", "10k", "--run", str(self.run)]
            argv += ["--resume"] if data["resume"] else ["--initial-model", str(self.initial)]
            for key, value in settings.items():
                if key != "epochs" and value is not None:
                    argv.extend([PARAMETERS[key][0], str(value)])
            mode = data.get("mode", "local")
            check(mode in ("generate", "local", "offline", "mixed", "join"), "未知训练模式。")
            if mode == "join":
                remote = lan.connection(data["address"], data["port"], data["token"])
                argv = {"remote": remote, "workers": settings["workers"], "output": self.exports}
            elif mode == "generate":
                model = self.sources().get(data.get("model", "initial"))
                check(model is not None, "请选择可用模型。")
                settings["games"] = 100
                settings["epochs"] = (settings["targetGames"] + 99) // 100
                argv = {
                    "model": model,
                    "output": self.exports,
                    "games": settings["targetGames"],
                    "workers": settings["workers"],
                    "simulations": settings["simulations"],
                }
            elif hub is not None:
                argv = {"options": argv, "inbox": hub.inbox}
            elif mode != "local":
                limit = current["offlineGames"] * (2 if mode == "mixed" else 1)
                check(settings["targetGames"] <= limit, f"导入数据不足，本次最多训练 {limit} 局。")
                argv.extend(["--import-dir", str(self.imports)])
                if mode == "mixed":
                    argv.append("--mix-local")
            self.mode = mode
            ctx = multiprocessing.get_context("spawn")
            receiver, sender = ctx.Pipe(duplex=False)
            self.command = ctx.Value("i", RUN)
            process = ctx.Process(target=worker, args=(argv, sender, self.command))
            try:
                process.start()
            finally:
                sender.close()
            self.progress = self.error = None
            self.settings = settings
            self.job_id = uuid4().hex
            self.state = "starting"
            self.monitor = threading.Thread(target=self._watch, args=(process, receiver), daemon=True)
            self.monitor.start()
            return self.status()

    def _watch(self, process, connection):
        result, error = "failed", "训练进程意外退出，请查看服务日志。"
        try:
            while True:
                event, value = connection.recv()
                with self.lock:
                    if event == "progress":
                        if self.hub and "boards" in value:
                            self.hub.publish(value.pop("boards"), value["course"], value["epoch"])
                        self.progress = value
                        if self.hub and value["stage"] == "saved":
                            try:
                                self.hub.saved(value["roundGames"], value.get("courseResult"))
                            except OSError, ValueError, KeyError, TypeError:
                                self.hub.halted = True
                                self.command.value = STOP
                                self.error = "本轮已保存，但分发权重读取失败。请检查模型文件。"

                        if self.state == "starting":
                            self.state = "running"
                    elif event == "paused":
                        if self.state == "pausing":
                            self.state = "paused"
                    else:
                        result, error = event, value
                        break
        except EOFError, OSError:
            pass
        finally:
            connection.close()
            process.join()
            process.close()
            with self.lock:
                if self.hub and self.error:
                    result, error = "failed", self.error
                self.state, self.error = result, error
                self.monitor = None
                if self.hub:
                    self.hub.halted = True
                    if result != "completed":
                        self.hub.close()
                        self.hub = None

    def control(self, op, data):
        allowed = {
            "pause": (("starting", "running"), PAUSE, "pausing"),
            "resume": (("paused",), RUN, "running"),
            "finish": (("starting", "running", "paused"), FINISH, "finishing"),
            "stop": (("starting", "running", "pausing", "paused", "finishing"), STOP, "stopping"),
        }
        with self.lock:
            check(
                self.monitor is not None and data.get("id") == self.job_id, "训练任务已变化，请刷新后重试。"
            )
            states, code, state = allowed[op]
            check(self.state in states, "当前训练状态无法执行该操作。")
            if self.hub and op in ("finish", "stop"):
                self.hub.halted = True
                if op == "finish" and (not self.progress or self.progress["stage"] in ("waiting", "saved")):
                    code = STOP
            self.state = state
            self.command.value = code
            return self.status()

    def close(self):
        with self.lock:
            self.closing = True
            if self.hub:
                self.hub.close()
                self.hub = None
            monitor = self.monitor
            if monitor:
                self.command.value = STOP
        if monitor:
            monitor.join()
