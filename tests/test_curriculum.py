import unittest
from dataclasses import asdict

from castle.curriculum import Course


class CurriculumTests(unittest.TestCase):
    def setUp(self):
        self.good = {"games": 64, "winRate": 0.95, "meanMargin": 5}

    def test_streak_and_replay(self):
        course = Course(42, 3000, 1)
        for epoch in range(5):
            jobs = course.schedule(range(100), epoch)
            self.assertEqual(jobs, [(42, i) for i in range(100)])
            baseline = self.good if epoch != 1 else dict(self.good, games=2)
            result = course.finish(jobs, baseline, self.good)
            self.assertEqual(result["streak"], [1, 0, 1, 2, 3][epoch])
        self.assertEqual(result["status"], "mastered")
        self.assertEqual(course.board, 43)
        restored = Course(**asdict(course))
        jobs = restored.schedule(range(1000), 6)
        self.assertEqual(jobs, course.schedule(range(1000), 6))
        self.assertEqual({j[0] if isinstance(j, tuple) else None for j in jobs}, {42, 43, None})

    def test_timeout_is_not_mastery(self):
        course = Course(5, 1, 1)
        result = course.finish([(5, 99)], self.good, self.good)
        self.assertEqual(result["status"], "limit")
        self.assertEqual(course.board, 6)
        self.assertFalse(course.mastered)

    def test_fixed_and_pool(self):
        course = Course(42, 0, 1)
        for i in range(3):
            course.finish(course.schedule(range(200), i), self.good, self.good)
        self.assertEqual(course.board, 42)
        pool = Course(42, 1, 3)
        self.assertEqual([b for b, _ in pool.evaluation(10, 4)], [42, 43, 44, 42])
        pool.finish(pool.schedule([1, 2], 1), self.good, self.good)
        self.assertEqual(pool.schedule([3, 4], 2), [(44, 3), (42, 4)])
