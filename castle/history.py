"""Training log and exported model metadata, also available to the standard-library server."""

import hashlib
import json
from functools import lru_cache


def read_history(run):
    path = run / "metrics.jsonl"
    if not path.is_file():
        return []
    rows = []
    previous = total = 0
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["epoch"] != previous + 1 or total is None:
            total = None
        else:
            total += row["games"]
        # Older exports recorded only the game count for the individual round.
        total = row.setdefault("totalGames", total)
        previous = row["epoch"]
        rows.append(row)
    return rows


def games_at(rows, epoch):
    if epoch == 0:
        return 0
    return next((row["totalGames"] for row in reversed(rows) if row["epoch"] == epoch), None)


def run_directory(path):
    return path.parent.parent if path.parent.name == "history" else path.parent


def model_info(path, data):
    if data["version"] == 1:
        return {
            "kind": "linear",
            "epoch": data.get("epochs"),
            "totalGames": data.get("games", 0) * data.get("epochs", 0) or None,
        }
    epoch = data.get("epoch")
    total = data.get("totalGames")
    if total is None and epoch is not None:
        try:
            total = games_at(read_history(run_directory(path)), epoch)
        except (KeyError, TypeError, ValueError, OSError):
            # A missing or damaged sidecar should never prevent loading valid weights.
            total = None
    return {"kind": "neural", "epoch": epoch, "totalGames": total}


def weight_id(data):
    """Ignore re-exports of the same promoted weights after an unsuccessful challenge."""
    weights = data["weights"]
    digest = hashlib.sha256(weights["data"].encode("ascii"))
    if "priorRemaining" in weights:
        digest.update(f":{weights['priorRemaining']}".encode("ascii"))
    return digest.digest()


@lru_cache(maxsize=8)
def _version(path, mtime_ns, size, inode):
    data = json.loads(path.read_text(encoding="utf8"))
    if data["version"] == 2:
        return data.get("epoch"), weight_id(data)
    return None, None


def model_version(path):
    try:
        stat = path.stat()
        return _version(path, stat.st_mtime_ns, stat.st_size, stat.st_ino)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None, None


def model_files(initial):
    """Only offer known exports from this run. Never interpret a client ID as a path."""
    run = run_directory(initial)
    exports = [run / "best.json", run / "latest.json", initial]
    history = sorted((run / "history").glob("epoch-*.json"), reverse=True)
    exports.extend(path for path in history if path.stem[6:].isdigit())
    return {path.relative_to(run).as_posix(): path for path in exports if path.is_file()}
