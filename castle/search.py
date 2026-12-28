"""Neural PUCT, UCT selection, paired scenarios, complete-turn proposals and terminal rollouts."""

import math
import random
import time

from .policy import PRESET
from .rules import random_result, resolve, step
from .state import FINISHED, check
from .tree import Tree, Value, decision_moves, placement_key


def margin_weight(raw):
    weight = float(raw)
    check(0 <= weight <= 0.005, "分差辅助系数须为 0–0.005。")
    return weight


def exploration_value(v, ours, weight):
    win = v.win if ours else 1 - v.win
    if not weight:
        return win
    return win + weight * math.tanh((v.margin if ours else -v.margin) / 15)


def reduced(node, e, minimum, own):
    if not e.value or e.visits < minimum or not node.best or node.best.visits < minimum:
        return False
    leader = node.best
    gap = (leader.value.win - e.value.win) * (1 if node.state.active == own else -1)
    return gap > 1.96 * math.sqrt(0.25 / e.visits + 0.25 / leader.visits)


class Search(Tree):
    def hierarchy(self, node, opts):
        return (
            not self.puct
            and opts["hierarchicalSearch"]
            and self.goals == ("win-rate", "win-rate")
            and node.state.hand <= 16
        )

    def expand_policy(self, node):
        from .neural import observe

        edges = list(node.edges.values())
        observation = observe(node.state, [e.move for e in edges])
        priors, v = self.policy.predict(observation)
        for e, p in zip(edges, priors, strict=True):
            e.prior = p
        # Stats always use the root seat. Two successive decisions may have the same actor.
        node.prediction = v if node.state.active == self.own else Value(v.opponent, v.own, 1 - v.win)
        return observation

    def puct_edge(self, node):
        pool = self.allowed(node)
        bonus = 1.5 * math.sqrt(1 + sum(e.visits for e in pool)) / (sum(e.prior for e in pool) or 1)

        def score(e):
            v = node.prediction
            if e.target and e.target.exact:
                v = e.value
            elif (
                e.target
                and e.target.kind == "chance"
                and any(branch.visits != branch.natural for branch in e.target.edges.values())
            ):
                # A manually chosen roll has no probability mass in the chance aggregate.
                v = e.value or node.prediction
            elif e.visits:
                v = e.target.stats.mean()
            # Never change stored probabilities, exact rankings or training labels.
            q = exploration_value(v, node.state.active == self.own, self.margin_weight)
            return q + bonus * e.prior / (1 + e.visits)

        return max(pool, key=score)

    def puct_sample(self, focus, trail, chance, first=None, stop=None):
        path = list(trail)
        node = focus
        while True:
            if stop is not None and stop.is_set():
                raise InterruptedError
            if node.kind == "terminal" or (node is not focus and node.exact):
                value = node.value
                break
            if node.kind == "chance":
                edge = self.chance(node, random_result(node.state, chance))
            else:
                if node.prediction is None:
                    self.expand_policy(node)
                if node is not focus and not node.stats.n:
                    value = node.prediction
                    break
                edge = first or (node.best if node.exact else self.puct_edge(node))
                first = None
            path.append((node, edge))
            node = self.follow(node, edge)
        return path, node, value, "puct", 0

    def visit_policy(self, simulations, rng, noise=False):
        """Search a fresh decision and return the aligned training example and visit policy."""
        node = self.root
        check(
            self.puct and node.kind == "decision" and not node.stats.n and simulations > 0,
            "PUCT 需要新的胜率决策节点和正数搜索预算。",
        )
        observation = self.expand_policy(node)
        edges = list(node.edges.values())
        if noise:
            draws = [rng.gammavariate(10 / len(edges), 1) for _ in edges]
            total = sum(draws)
            for edge, draw in zip(edges, draws):
                edge.prior = 0.75 * edge.prior + 0.25 * draw / total
        for _ in range(simulations):
            self.commit(0, self.puct_sample(node, (), rng))
            if node.exact:
                return observation, [float(e is node.best) for e in edges]
        return observation, [e.visits / simulations for e in edges]

    def select(self, node, rng, opts, mode):
        s = node.state
        pool = self.allowed(node)
        if len(pool) == 1:
            return pool[0]
        if not node.ranked:
            edges = list(node.edges.values())
            for e, score in zip(edges, self.policy.rank(s, [e.move for e in edges])):
                e.prior = score
            node.ranked = True
        hierarchical = self.hierarchy(node, opts)
        sub = hierarchical and s.placed
        minimum = opts["subactionMinimumSamples" if sub else "minimumSamples"]
        explore = opts["subactionExplorationRate" if sub else "explorationRate"]
        goal = self.goals[int(s.active != self.own)]
        if hierarchical and s.placement:
            width = max(3, 2 + int(1.8 * math.sqrt(node.stats.n / minimum)))
            if mode == "discover":
                unused = [e for e in pool if e.visits == 0]
                if unused:
                    return max(unused, key=lambda e: e.prior)
            ordered = sorted(pool, key=lambda e: e.prior, reverse=True)
            pool = ordered[:width]
            if node.best and node.best not in pool:
                pool.append(node.best)
        if mode == "review" and s.active != self.own and goal == "win-rate":
            candidates = [
                e
                for e in pool
                if e.visits < opts["replyReviewSamples"] and not reduced(node, e, minimum, self.own)
            ]
            if candidates:
                return min(candidates, key=lambda e: (e.visits, -e.prior))
        least = min(pool, key=lambda e: (e.visits, -e.prior))
        if least.visits < minimum:
            return least
        if mode == "verify" and node.best in pool:
            return node.best
        if goal == "win-rate" and node.stats.n % 64:
            pool = [e for e in pool if not reduced(node, e, minimum, self.own)] or pool
        if rng.random() < explore:
            return rng.choice(pool)

        def uct(e):
            if not e.value or not e.visits:
                return math.inf
            value = self.utility(node, e.value)[0]
            scale = 1 if goal == "win-rate" else 15
            bonus = PRESET["exploration"] * math.sqrt(math.log(node.stats.n + 1) / e.visits)
            return value / scale + bonus + 0.2 * e.prior / (1 + e.visits)

        return max(pool, key=uct)

    def rollout(self, s, rng, chance, stop):
        for _ in range(1024):
            if stop.is_set():
                raise InterruptedError
            if s.phase == FINISHED:
                return self.terminal(s)
            if s.chance:
                resolve(s, random_result(s, chance))
                continue
            moves = decision_moves(s)
            filt = self.filters.get((s.hand, s.active)) if s.placement else None
            if filt:
                moves = [m for m in moves if placement_key(s, m) in filt] or moves
            step(s, self.policy.choose(s, moves, rng))
        raise ValueError("对局行动数超出上限。")

    def sample(self, focus, trail, seed, first, opts, stop):
        if self.puct:
            return self.puct_sample(focus, trail, random.Random(seed), first, stop)
        rng = random.Random(seed)
        chance = random.Random(seed)
        node = focus
        path = list(trail)
        mode = "regular"
        review = opts["replyReviewPercent"]
        extra = min(35, 100 - review) if self.hierarchy(node, opts) else 0
        draw = rng.randrange(100)
        if draw < review and self.goals[1] == "win-rate":
            mode = "review"
        elif draw >= 100 - round(extra * 2 / 7):
            mode = "discover"
        elif draw >= 100 - extra:
            mode = "verify"
        package = None
        reused = 0
        while node.kind != "terminal":
            if stop.is_set():
                raise InterruptedError
            if node.kind == "chance":
                e = self.chance(node, random_result(node.state, chance))
                package = None
            elif first is not None:
                e, first = first, None
            else:
                if node.state.placement:
                    package = None
                    if mode == "verify" and self.hierarchy(node, opts):
                        proposal = self.packages.get(node.scope)
                        if proposal and proposal[0] is not node:
                            package = list(proposal[1])
                e = None
                if package:
                    cmd = package.pop(0)
                    e = next((item for item in self.allowed(node) if item.id == cmd), None)
                    if not e:
                        package = None
                if e is None:
                    e = self.select(node, rng, opts, mode)
            path.append((node, e))
            node = self.follow(node, e)
            if package is not None and not package:
                if node.kind != "decision" or node.state.placement:
                    reused += 1
                package = None
            # Expand through the rest of this hand and the first response. The
            # subsequent simulation does not allocate a tree node per move.
            if (
                not e.visits
                and not package
                and (node.state.placement or node.kind == "chance")
                and (node.state.hand > focus.state.hand + 1 or len(path) - len(trail) >= 12)
            ):
                break
        value = (
            node.value if node.kind == "terminal" else self.rollout(node.state.clone(), rng, chance, stop)
        )
        return path, node, value, mode, reused

    def commit(self, trail_length, sample):
        path, leaf, value, mode, reused = sample
        self.borrowed += reused
        leaf.stats.add(value)
        if leaf.kind == "chance":
            leaf.direct.add(value)
        self.backup(leaf)
        line = []
        for i in range(len(path) - 1, -1, -1):
            node, e = path[i]
            if i < trail_length:
                node.biased = True
            node.stats.add(value)
            e.visits += 1
            if mode == "verify":
                e.reviews += 1
            if node.kind == "chance":
                if i >= trail_length:
                    e.natural += 1
                line = []
            else:
                line.append(e.id)
            self.backup(node)
            if mode != "puct" and node.state.placement:
                commands = tuple(reversed(line))
                count = node.trials.get(commands, 0) + 1
                node.trials[commands] = count
                if count == 4:
                    self.verified += 1
                if node.best is e and count >= 4:
                    self.packages[node.scope] = node, commands
                line = []

    def job(self, data, opts, compare):
        focus, trail = self.walk(data.get("path"))
        check(all(e in self.allowed(n) for n, e in trail), "请先开启路径上的动作并检查落点筛选。")
        check(focus.kind != "terminal", "当前节点已到终局。")
        group = [None]
        target = None
        if compare:
            ids = data["actions"]
            samples = data["samples"]
            valid = {e.id: e for e in self.allowed(focus)}
            check(
                focus.kind == "decision"
                and ids
                and len(set(ids)) == len(ids)
                and all(i in valid for i in ids),
                "请选择当前决策节点已开启的动作，每个动作只能选一次。",
            )
            check(type(samples) is int and samples >= 1, "每个动作至少模拟一次。")
            group = [valid[i] for i in ids]
            target = samples * len(ids)
        elif focus.state.phase == 0 and not focus.state.placed and self.hierarchy(focus, opts):
            group = self.allowed(focus)
        return focus, trail, group, target

    def run(self, job, opts, stop):
        focus, trail, group, target = job
        next_frame = 0
        completed = 0
        try:
            while not stop.is_set() and (target is None or completed < target):
                if time.monotonic() >= next_frame:
                    self.solve(focus, trail, 0.02)
                seed = self.rng.getrandbits(64)
                batch = []
                for e in group:
                    batch.append(self.sample(focus, trail, seed, e, opts, stop))
                    if time.monotonic() >= next_frame and len(batch) < len(group):
                        yield "running", completed
                        next_frame = time.monotonic() + 0.25
                if target is not None:
                    focus.biased = True
                for sample in batch:
                    self.commit(len(trail), sample)
                completed += len(batch)
                if completed != target and time.monotonic() >= next_frame:
                    yield "running", completed
                    next_frame = time.monotonic() + 0.25
        except InterruptedError:
            pass
        yield "stopped" if stop.is_set() else "complete", completed
