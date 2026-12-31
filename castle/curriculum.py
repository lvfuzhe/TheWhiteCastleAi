"""Local opening curriculum. Only public setup and first dice are repeated."""

import random
from dataclasses import asdict, dataclass, field


@dataclass
class Course:
    start: int
    limit: int
    count: int
    index: int = 0
    games: int = 0
    streak: int = 0
    mastered: list = field(default_factory=list)

    @property
    def board(self):
        return (self.start + self.index - 1) % (2**30 - 1) + 1

    def pool_board(self, offset):
        return (self.start - 1 + offset % self.count) % (2**30 - 1) + 1

    def evaluation(self, start, size):
        return [
            (self.pool_board(i) if self.count > 1 else self.board, 2**32 + start + i) for i in range(size)
        ]

    def schedule(self, seeds, epoch):
        rng = random.Random(f"course:{self.start}:{epoch}")
        n = len(self.mastered)
        focus, review = next(
            (focus, review)
            for maximum, focus, review in (
                (0, 100, 0),
                (5, 70, 20),
                (20, 50, 30),
                (50, 30, 40),
                (float("inf"), 20, 30),
            )
            if n <= maximum
        )
        jobs = []
        for i, seed in enumerate(seeds):
            draw = rng.randrange(100)
            if self.count > 1:
                board = self.pool_board(self.games + i)
            elif draw < focus:
                board = self.board
            elif draw < focus + review:
                board = rng.choice(self.mastered)
            else:
                jobs.append(seed)
                continue
            jobs.append((board, seed))
        return jobs

    def finish(self, jobs, baseline, frozen):
        focused = sum(isinstance(j, tuple) and j[0] == self.board for j in jobs)
        self.games += len(jobs) if self.count > 1 else focused
        passed = (
            baseline["games"] >= 32
            and baseline["winRate"] >= 0.9
            and frozen["winRate"] >= 0.7
            and frozen["meanMargin"] > 0
        )
        self.streak = self.streak + 1 if passed else 0
        if not self.limit or self.count > 1:
            status = "fixed"
        elif self.streak >= 3 and self.games >= 500:
            status = "mastered"
        elif self.games >= self.limit:
            status = "limit"
        else:
            status = "training"
        report = {
            "board": self.board,
            "focused": focused,
            "games": self.games,
            "streak": self.streak,
            "status": status,
            "baseline": baseline,
            "frozen": frozen,
            "settings": {"boardSeed": self.start, "boardLimit": self.limit, "boardCount": self.count},
        }
        if status in ("mastered", "limit"):
            if status == "mastered":
                self.mastered.append(self.board)
            self.index += 1
            self.games = self.streak = 0
        report.update(nextBoard=self.board, mastered=len(self.mastered))
        return report

    def snapshot(self, frozen):
        return {"course": asdict(self), "weights": frozen.state_dict()}
