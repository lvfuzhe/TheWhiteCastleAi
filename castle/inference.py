"""One accelerator in the parent process serves independent CPU search trees."""

import threading
from collections import defaultdict
from multiprocessing.connection import wait
from time import perf_counter


class RemotePolicy:
    """Exactly one outstanding leaf per actor, with no shared search statistics."""

    def __init__(self, index, policy):
        self.index = index
        self.margin_weight = getattr(policy, "margin_weight", 0.0)
        self.predictions = 0

    def predict(self, observation):
        self.channel.send((self.index, observation))
        result = self.channel.recv()
        if isinstance(result, str):
            raise RuntimeError(result)  # noqa: TRY004 - remote inference failure
        self.predictions += 1
        return result


class Batcher:
    def __init__(self, players, workers, ctx):
        self.players = players
        self.actors = tuple(
            RemotePolicy(i, player) if hasattr(player, "net") else player
            for i, player in enumerate(players)
        )
        self.channels, clients = zip(*(ctx.Pipe() for _ in range(workers)))
        self.endpoints = (ctx.Value("i", 0), clients)
        self.done = threading.Event()
        self.batches = 0
        self.observations = 0
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def close(self):
        self.done.set()
        self.thread.join()
        for connection in (*self.channels, *self.endpoints[1]):
            connection.close()

    def _serve(self):
        while not self.done.is_set():
            ready = wait(self.channels, timeout=0.05)
            if not ready:
                continue
            # Coalesce requests briefly, never wait for an inactive or finished actor.
            deadline = perf_counter() + 0.0005
            remaining = set(self.channels).difference(ready)
            while remaining and (delay := deadline - perf_counter()) > 0:
                more = wait(remaining, timeout=delay)
                if not more:
                    break
                ready.extend(more)
                remaining.difference_update(more)
            groups = defaultdict(list)
            for channel in ready:
                index, observation = channel.recv()
                groups[index].append((channel, observation))
            for index, group in groups.items():
                connections, observations = zip(*group)
                try:
                    results = self.players[index].predict_batch(observations)
                    self.batches += 1
                    self.observations += len(group)
                except Exception as exc:  # noqa: BLE001 - release every waiting search on failure
                    results = [f"批量推理失败。{exc}"] * len(group)
                for connection, result in zip(connections, results, strict=True):
                    connection.send(result)
