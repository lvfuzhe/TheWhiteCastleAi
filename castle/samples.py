"""Offline tools for the local search sample library. No service or network required."""

import argparse
import json
import random
import sys
from pathlib import Path

from .collector import GOALS, collect
from .dataset import MIN_VISITS, Dataset, restore_state
from .devices import DEVICES
from .policy import Policy
from .search import Search, margin_weight
from .state import check
from .storage import DEFAULT_DIR, Store


def import_archives(dataset, directory, ids):
    store = Store(directory)
    if not ids:
        ids = [entry["id"] for entry in store.list(True)]
    changes = 0
    for key in ids:
        _, saved, tree = store.load(key, True)
        focus, _ = tree.walk(saved.get("path"))
        changes += dataset.add(collect(tree, tree.root))
        if focus is not tree.root:
            changes += dataset.add(collect(tree, focus))
    return changes


def reanalyze(dataset, model, simulations, limit, weight=0.0, device="auto"):
    import torch

    torch.set_num_threads(1)
    policy = Policy.load(model)
    policy.margin_weight = margin_weight(weight)
    check(hasattr(policy, "predict"), "重搜需要策略价值网络。")
    policy.use_device(device)
    check(simulations >= MIN_VISITS and limit > 0, f"重搜次数至少 {MIN_VISITS}，局面数须为正。")
    changes = 0
    for row in list(dataset.records(pending=True, limit=limit)):
        tree = Search(restore_state(row["state"]), GOALS, policy)
        if tree.root.state.hand >= 17:
            tree.solve(tree.root, [], budget=0.25)
        if not tree.root.exact:
            tree.visit_policy(simulations, random.Random())
        changes += dataset.add(collect(tree, tree.root, limit=1))
    if policy.device_warning:
        print(policy.device_warning, file=sys.stderr)
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("stats")
    commands.add_parser("export").add_argument("file", type=Path)
    commands.add_parser("merge").add_argument("files", nargs="+", type=Path)
    archives = commands.add_parser("archives")
    archives.add_argument("ids", nargs="*", help="archive IDs, default all local searches")
    search = commands.add_parser("reanalyze")
    search.add_argument("--model", required=True, type=Path)
    search.add_argument("--device", choices=DEVICES, default="auto")
    search.add_argument("--margin-weight", type=margin_weight, default=0.0)
    search.add_argument("--simulations", default=128, type=int)
    search.add_argument("--limit", default=100, type=int)
    args = parser.parse_args()
    dataset = Dataset(args.data_dir / "samples.sqlite3")
    changes = 0
    try:
        if args.command == "export":
            dataset.export(args.file)
        elif args.command == "merge":
            changes = dataset.merge(args.files)
        elif args.command == "archives":
            changes = import_archives(dataset, args.data_dir, args.ids)
        elif args.command == "reanalyze":
            changes = reanalyze(
                dataset, args.model, args.simulations, args.limit, args.margin_weight, args.device
            )
    except (ValueError, KeyError, TypeError, OSError, EOFError, IndexError, AttributeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"changed": changes, **dataset.stats()}))


if __name__ == "__main__":
    main()
