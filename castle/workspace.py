"""A single local analysis session shared between browser tabs."""

import sqlite3
from threading import Event, RLock

from . import editor
from .catalog import catalog
from .collector import collect
from .dataset import Dataset
from .history import read_history, run_directory
from .policy import BASELINE, MODEL, Policy
from .report import describe
from .rules import generate
from .search import Search
from .state import check
from .storage import DEFAULT_DIR, Store
from .tree import goals, options


class Workspace:
    def __init__(self, directory=DEFAULT_DIR, model=MODEL):
        self.lock = RLock()
        self.store = Store(directory)
        self.samples = Dataset(self.store.root / "samples.sqlite3")
        self.pause_file = self.store.root / "collection.paused"
        self.collecting = not self.pause_file.exists()
        self.collection_error = None
        self.model = model
        self.root = generate(42, 1)
        self.tree = None
        self.revision = 0
        self.running = None
        self.stop = None

    def idle(self, data=None):
        check(self.running is None, "请先停止正在运行的分析。")
        check(data is None or data["revision"] == self.revision, "局面已在另一个页面修改，请刷新后重试。")

    def replace(self, state, tree=None):
        position = editor.view(state, self.revision + 1)
        self.revision += 1
        self.root, self.tree = state, tree
        return position

    def position(self, path):
        if not path:
            return self.root
        check(self.tree, "搜索路径已失效，请返回根节点。")
        return self.tree.walk(path)[0].state

    def analysis(self, data):
        strategies = goals(data)
        mode = data.get("policy", "heuristic")
        check(mode in ("heuristic", "model"), "请选择有效的模拟策略。")
        if (
            self.tree is None
            or self.tree.goals != strategies
            or (self.tree.policy is BASELINE) != (mode == "heuristic")
        ):
            check(mode == "heuristic" or self.model.is_file(), "未找到模型，请先执行训练。")
            policy = BASELINE if mode == "heuristic" else Policy.load(self.model)
            self.tree = Search(self.root, strategies, policy)
        return self.tree

    def tree_view(self, op, data):
        opts = options(data.get("options"))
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
            run = run_directory(self.model)
            return {"model": self.model.name, "rows": read_history(run)}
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
                trained = self.tree is not None and self.tree.policy is not BASELINE
                return {
                    "available": self.model.is_file() or trained,
                    "policy": "model" if trained else "heuristic",
                    "strategies": self.tree.goals if self.tree else None,
                }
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
                check(data["settings"].get("policy", mode) == mode, "模拟策略已切换，请刷新后重试。")
                return self.store.save(self.root, data, self.tree)
            if path in ("configurations/load", "search/archives/load"):
                s, saved, tree = self.store.load(data["id"], path.startswith("search"))
                if tree is None:
                    return {"position": self.replace(s), "setup": saved["setup"]}
                node, trail = tree.walk(saved["path"])
                settings = saved["settings"]
                settings["policy"] = "heuristic" if tree.policy is BASELINE else "model"
                opts = options(settings["options"])
                result = describe(tree, node, trail, opts, self.revision + 1, tree.solve(node, trail))
                self.replace(s, tree)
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
            opts = options(data.get("options"))
            tree = self.analysis(data)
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
        last = done = 0
        try:
            for status, done in tree.run(job, opts, stop):
                if done - last >= 2048 or (status != "running" and done > last):
                    self.capture(tree, focus)
                    last = done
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
