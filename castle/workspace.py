"""A single local analysis session shared between browser tabs."""

import sqlite3
from pathlib import Path
from threading import Event, RLock
from time import perf_counter

from . import editor
from .catalog import catalog
from .collector import GOALS, collect
from .dataset import Dataset
from .devices import DEVICES, available
from .history import model_files, model_version, read_history, run_directory
from .policy import BASELINE, MODEL, Policy
from .report import describe
from .rules import generate
from .search import ROLLOUTS, Search, margin_weight
from .state import check
from .storage import DEFAULT_DIR, Store
from .training import Training
from .tree import goals, options


def default_model():
    # Keep local training runs and their history available after installing the bundled model.
    for name in ("puct-local", "puct-demo"):
        local = MODEL.parent / name / "best.json"
        if local.is_file():
            return local
    return MODEL.parent / "puct" / "best.json"


def request_policy(data):
    # Older clients could send per-seat goals without specifying a rollout policy.
    if "policy" in data:
        return data["policy"]
    return "heuristic" if "ownStrategy" in data or "opponentStrategy" in data else "active"


class Workspace:
    def __init__(self, directory=DEFAULT_DIR, model=None, weight=0.0, training_dir=None, device="auto"):
        self.lock = RLock()
        self.store = Store(directory)
        self.samples = Dataset(self.store.root / "samples.sqlite3")
        self.pause_file = self.store.root / "collection.paused"
        self.collecting = not self.pause_file.exists()
        self.collection_error = None
        check(device in DEVICES, "请选择有效的推理设备。")
        self.device = device
        self.search_mode = "low"
        self.initial_model = self.model = model or default_model()
        original = run_directory(self.initial_model)
        bundled = (MODEL.parent / "puct").resolve()
        if training_dir is None:
            training_dir = (
                original
                if original.resolve() != bundled and (original / "checkpoint.pt").is_file()
                else MODEL.parent / "puct-local"
            )
        check(Path(training_dir).resolve() != bundled, "仓库模型目录不能用于训练。")
        self.training = Training(Path(training_dir), self.initial_model, self.samples.path)
        self.margin_weight = margin_weight(weight)
        self.archive_options = None
        self.root = generate(42, 1)
        self.tree = None
        self.revision = 0
        self.running = None
        self.stop = None

    def idle(self, data=None):
        check(self.running is None, "请先停止正在运行的分析。")
        check(data is None or data["revision"] == self.revision, "局面已在另一个页面修改，请刷新后重试。")

    def replace(self, state, tree=None, archive_options=None):
        position = editor.view(state, self.revision + 1)
        self.revision += 1
        self.root, self.tree = state, tree
        self.archive_options = archive_options
        return position

    def position(self, path):
        if not path:
            return self.root
        check(self.tree, "搜索路径已失效，请返回根节点。")
        return self.tree.walk(path)[0].state

    def available_models(self):
        files = model_files(self.initial_model)
        run = self.training.run
        if run.resolve() != run_directory(self.initial_model).resolve():
            files.update({"training/" + key: path for key, path in model_files(run / "best.json").items()})
        return files

    def policy_status(self):
        trained = self.tree is not None and self.tree.policy is not BASELINE
        active = getattr(self.tree.policy, "weight_id", None) if trained else None
        choices = []
        updated = False
        files = self.available_models()
        selected = next((key for key, path in files.items() if path == self.model), None)
        for key, path in files.items():
            if key.removeprefix("training/").startswith("history/") and key != selected:
                epoch = int(path.stem[6:])
            else:
                epoch, version = model_version(path)
                if version is None:
                    continue
                if key == selected:
                    updated = active is not None and active != version
            choices.append({"id": key, "epoch": epoch})
        return {
            "available": self.model.is_file() or trained,
            "policy": "model" if self.tree is None or trained else "heuristic",
            "strategies": self.tree.goals if self.tree else GOALS,
            "revision": self.revision,
            "models": choices,
            "devices": available(),
            "device": self.device,
            "searchMode": self.search_mode,
            "selected": selected,
            "updated": updated,
            "archive": self.archive_options is not None,
        }

    def model_tree(self, path, device, mode=None):
        mode = mode or self.search_mode
        if mode == "heuristic":
            return Search(self.root, GOALS)
        check(mode in ROLLOUTS, "未知终局模拟策略。")
        check(path.is_file(), "未找到晋级模型，请先训练或选择已有的神经网络。")
        policy = Policy.load(path)
        check(hasattr(policy, "predict"), "新搜索需要策略价值网络，请选择神经网络模型。")
        policy.margin_weight = self.margin_weight
        policy.use_device(device)
        tree = Search(self.root, GOALS, policy)
        tree.rollout_mode = mode
        return tree

    def search_options(self, data):
        return options(self.archive_options if request_policy(data) == "active" else data.get("options"))

    def analysis(self, data):
        # New browser searches have one objective. Loaded archives keep their original settings.
        mode = request_policy(data)
        if mode == "active":
            if self.tree is None or (
                self.archive_options is None and not self.tree.puct and self.search_mode != "heuristic"
            ):
                self.tree = self.model_tree(self.model, self.device)
            return self.tree
        strategies = goals(data)
        check(mode in ("heuristic", "model"), "请选择有效的模拟策略。")
        if (
            self.tree is None
            or self.tree.goals != strategies
            or (self.tree.policy is BASELINE) != (mode == "heuristic")
        ):
            check(mode == "heuristic" or self.model.is_file(), "未找到模型，请先执行训练。")
            policy = BASELINE if mode == "heuristic" else Policy.load(self.model)
            if policy is not BASELINE:
                policy.margin_weight = self.margin_weight
                if hasattr(policy, "use_device"):
                    policy.use_device(self.device)
            self.tree = Search(self.root, strategies, policy)
            if self.tree.puct:
                self.tree.rollout_mode = self.search_mode if self.search_mode in ROLLOUTS else "low"
            self.archive_options = None
        return self.tree

    def tree_view(self, op, data):
        opts = self.search_options(data)
        tree = self.analysis(data)
        node, trail = tree.walk(data.get("path"), data.get("fold", False))
        if op == "roll":
            dice = data["dice"]
            check(
                node.state.roll and editor.numbers(dice, 9, 1, 6),
                "只能在轮末为每种颜色指定三颗 1–6 的骰点。",
            )
            result = tuple(x for i in (0, 3, 6) for x in sorted(dice[i : i + 3]))
            edge = tree.chance(node, result, True)
            trail.append((node, edge))
            node = tree.follow(node, edge)
        elif op:
            tree.change(node, trail, op, data)
        was_exact = node.exact
        pending = tree.solve(node, trail)
        if node.exact and not was_exact:
            self.capture(tree, node)
        return describe(tree, node, trail, opts, self.revision, pending)

    def capture(self, tree, focus):
        if not self.collecting:
            return
        try:
            self.samples.add(collect(tree, focus))
            self.collection_error = None
        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            OverflowError,
            OSError,
            sqlite3.Error,
        ) as exc:
            # A locked library or invalid edited position must not interrupt the search.
            self.collection_error = str(exc)

    def handle(self, path, data=None):
        if path == "samples":
            if data is not None:
                with self.lock:
                    check(type(data.get("enabled")) is bool, "请选择是否采集。")
                    if data["enabled"]:
                        self.pause_file.unlink(missing_ok=True)
                    else:
                        self.store.root.mkdir(parents=True, exist_ok=True)
                        self.pause_file.touch()
                    self.collecting = data["enabled"]
            return {**self.samples.stats(), "enabled": self.collecting, "error": self.collection_error}

        if path == "training":
            run = self.training.run
            if not (run / "metrics.jsonl").exists():
                run = run_directory(self.model)
            return {"model": self.model.name, "directory": run.name, "rows": read_history(run)}
        if path == "training/status":
            return self.training.status()
        if path == "training/start":
            return self.training.start(data)
        if path in ("training/pause", "training/resume", "training/finish", "training/stop"):
            return self.training.control(path.split("/")[1], data)
        if path == "catalog":
            return catalog()
        if path == "configurations" and data is None:
            return self.store.list(False)
        if path == "search/archives" and data is None:
            return self.store.list(True)
        with self.lock:
            if path == "position" and data is None:
                return editor.view(self.root, self.revision)
            if path == "policy":
                return self.policy_status()
            if path == "search/stop":
                if self.running is not None and data["id"] == self.running:
                    self.stop.set()
                return None
            if path == "setup":
                self.idle()
                return self.replace(generate(data["seed"], data["hand"]))
            if path == "position/stage":
                edits = data["edits"]
                self.idle(edits)
                s = editor.edit(self.position(edits.get("path")), edits, data["stage"])
                return editor.view(s, self.revision)
            self.idle(data)
            if path == "policy/select":
                model = self.available_models().get(data["id"])
                check(model is not None, "模型不存在，请刷新后重试。")
                device = data.get("device", self.device)
                mode = data.get("searchMode", "low")
                check(mode in (*ROLLOUTS, "heuristic"), "未知搜索策略。")
                tree = self.model_tree(model, device, mode)
                self.search_mode = mode
                self.model, self.device = model, device
                return self.replace(self.root, tree)
            if path == "position":
                return self.replace(editor.edit(self.position(data.get("path")), data))
            if path == "configurations":
                s = self.position(data.get("path"))
                if data.get("edits"):
                    s = editor.edit(s, data["edits"])
                return self.store.save(s, data)
            if path == "search/archives":
                check(self.tree, "请先搜索。")
                mode = "heuristic" if self.tree.policy is BASELINE else "model"
                if request_policy(data["settings"]) == "active":
                    data["settings"].update(
                        policy=mode,
                        ownStrategy=self.tree.goals[0],
                        opponentStrategy=self.tree.goals[1],
                        options=self.search_options(data["settings"]),
                    )
                check(data["settings"].get("policy", mode) == mode, "模拟策略已切换，请刷新后重试。")
                return self.store.save(self.root, data, self.tree)
            if path in ("configurations/load", "search/archives/load"):
                s, saved, tree = self.store.load(data["id"], path.startswith("search"))
                if tree is None:
                    return {"position": self.replace(s), "setup": saved["setup"]}
                if hasattr(tree.policy, "use_device"):
                    tree.policy.use_device(self.device)
                node, trail = tree.walk(saved["path"])
                settings = saved["settings"]
                settings["policy"] = "heuristic" if tree.policy is BASELINE else "model"
                opts = options(settings["options"])
                result = describe(tree, node, trail, opts, self.revision + 1, tree.solve(node, trail))
                self.replace(s, tree, opts)
                return {
                    "position": result["position"],
                    "tree": result,
                    "setup": saved["setup"],
                    "settings": settings,
                }
            if path in (
                "tree",
                "tree/roll",
                "tree/branch",
                "tree/placement-filter",
                "tree/branch/close-below",
            ):
                return self.tree_view(path[5:], data)
            raise ValueError("未知操作。")

    def start(self, data, compare):
        with self.lock:
            self.idle(data)
            check(isinstance(data["id"], str) and data["id"], "缺少搜索编号。")
            opts = self.search_options(data)
            tree = self.analysis(data)
            check(
                not tree.puct or tree.rollout_mode, "旧网络估值存档仅供查看，请重新载入模型后开始终局搜索。"
            )
            job = tree.job(data, opts, compare)
            self.running = data["id"]
            self.stop = Event()
            return self.frames(tree, job, opts, self.stop)

    def release(self, stop):
        with self.lock:
            if stop is self.stop:
                self.running = self.stop = None

    def frames(self, tree, job, opts, stop):
        focus, trail, _, target = job
        started = perf_counter()
        before = getattr(tree.policy, "predictions", 0)
        last = done = 0
        try:
            for status, done in tree.run(job, opts, stop):
                if done - last >= 2048 or (status != "running" and done > last):
                    self.capture(tree, focus)
                    last = done
                if tree.puct:
                    count = tree.policy.predictions - before
                    elapsed = perf_counter() - started
                    tree.inferences_per_second = round(count / elapsed, 1)
                    tree.terminals_per_second = round(done / elapsed, 2)
                frame = {
                    "status": status,
                    "iterations": tree.root.stats.n,
                    "completed": done,
                    "target": target,
                    "tree": describe(tree, focus, trail, opts, self.revision),
                }
                if status != "running":
                    self.release(stop)
                yield frame
        finally:
            stop.set()
            try:
                if done > last:
                    self.capture(tree, focus)
            finally:
                self.release(stop)
