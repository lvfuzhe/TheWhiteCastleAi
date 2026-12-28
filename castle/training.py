"""Server-owned self-play job. PyTorch and its workers live in a separate process."""

import importlib.util
import multiprocessing
import signal
import threading
import time
import traceback
from functools import partial
from uuid import uuid4

from .devices import DEVICES, available
from .history import model_version, read_history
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
    "simulations": ("--simulations", TEN_K["simulations"], 1, 4096),
    "workers": ("--workers", TEN_K["workers"], 1, 32),
    "evalGames": ("--eval-games", TEN_K["eval_games"], 1, 1000),
    "samplePercent": ("--sample-share", 20, 0, 99),
    "batchSize": ("--batch-size", TEN_K["batch_size"], 1, 2048),
    "capacity": ("--capacity", TEN_K["capacity"], 1, 262144),
    "updates": ("--updates", TEN_K["updates"], 0, 10000),
    "lr": ("--lr", TEN_K["lr"], 0, 0.1),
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
        if command.value == STOP or (command.value == FINISH and frame["stage"] == "saved"):
            raise Stopped

    try:
        import torch

        from .selfplay import parse_args, train

        torch.set_num_threads(1)
        check_stop(command)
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
    def __init__(self, run, initial, samples):
        self.run = run
        self.initial = initial
        self.samples = samples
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
                "devices": available(),
                "id": self.job_id,
                "state": self.state,
                "active": self.monitor is not None,
                "settings": self.settings or self.defaults(),
                "progress": self.progress,
                "error": self.error,
                "unavailable": reason,
                "directory": self.run.name,
                "checkpoint": checkpoint,
                "initialEpoch": initial_epoch,
                "savedEpoch": last.get("epoch"),
                "totalGames": last.get("totalGames"),
            }

    def start(self, data):
        with self.lock:
            check(not self.closing and self.monitor is None, "已有训练任务正在运行。")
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
            argv = ["--preset", "10k", "--run", str(self.run), "--samples", str(self.samples)]
            argv += ["--resume"] if data["resume"] else ["--initial-model", str(self.initial)]
            for key, value in settings.items():
                if key != "epochs" and value is not None:
                    argv.extend([PARAMETERS[key][0], str(value / 100 if key == "samplePercent" else value)])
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
                        self.progress = value
                        if self.state == "starting":
                            self.state = "running"
                    elif event == "paused":
                        if self.state == "pausing":
                            self.state = "paused"
                    else:
                        result, error = event, value
                        break
        except (EOFError, OSError):
            pass
        finally:
            connection.close()
            process.join()
            process.close()
            with self.lock:
                self.state, self.error = result, error
                self.monitor = None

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
            self.state = state
            self.command.value = code
            return self.status()

    def close(self):
        with self.lock:
            self.closing = True
            monitor = self.monitor
            if monitor:
                self.command.value = STOP
        if monitor:
            monitor.join()
