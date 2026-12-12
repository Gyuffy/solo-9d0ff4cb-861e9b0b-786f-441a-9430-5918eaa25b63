"""随机暴力对拍：小规模穷举验证 solve_minimax 的最优性与正确性。"""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from scheduler import solve_minimax  # noqa: E402


def brute_force(a, b, base, total, E, H):
    """穷举所有满足区间/开口/总量约束的整数解，返回最小最大偏差；无解返回 None。"""
    n = len(a)
    best = None

    def recurse(i, prefix, dev):
        nonlocal best
        if best is not None and dev >= best:
            return
        if i == n:
            if prefix != total:
                return
            if best is None or dev < best:
                best = dev
            return
        lo = a[i]
        hi = min(b[i], total - prefix)
        for xi in range(lo, hi + 1):
            p = prefix + xi
            if E[i] is not None and p < E[i]:
                continue
            if H[i] is not None and p > H[i]:
                continue
            recurse(i + 1, p, max(dev, abs(xi - base[i])))

    recurse(0, 0, 0)
    return best


class BruteForceTests(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = random.Random(20261212)
        for trial in range(400):
            n = rng.randint(1, 4)
            base = [rng.randint(0, 6) for _ in range(n)]
            cap = [base[j] + rng.randint(0, 6) for j in range(n)]
            a = [rng.randint(0, base[j]) for j in range(n)]
            b = cap
            total = sum(base)
            E = [None] * n
            H = [None] * n
            for i in range(n):
                if rng.random() < 0.4:
                    E[i] = rng.randint(0, total)
                if rng.random() < 0.4:
                    H[i] = rng.randint(0, total)

            x = solve_minimax(a, b, base, total, E, H)
            expected = brute_force(a, b, base, total, E, H)

            if expected is None:
                self.assertIsNone(x, f"trial {trial}: 算法误报可行 {x}")
                continue

            self.assertIsNotNone(x, f"trial {trial}: 算法漏报可行")
            # 解必须满足所有硬约束。
            self.assertEqual(sum(x), total)
            prefix = 0
            for i in range(n):
                self.assertGreaterEqual(x[i], a[i])
                self.assertLessEqual(x[i], b[i])
                prefix += x[i]
                if E[i] is not None:
                    self.assertGreaterEqual(prefix, E[i])
                if H[i] is not None:
                    self.assertLessEqual(prefix, H[i])
            # 偏差必须等于暴力最优。
            got = max(abs(x[i] - base[i]) for i in range(n))
            self.assertEqual(got, expected, f"trial {trial}: 非最优 {x}")

    def test_frozen_remaining_matches_brute_force(self):
        """模拟“取到一半”：某段下界抬到已取样点数，验证仍求最优。"""
        rng = random.Random(777)
        for _ in range(200):
            n = rng.randint(2, 4)
            base = [rng.randint(1, 6) for _ in range(n)]
            b = [base[i] + rng.randint(0, 5) for i in range(n)]
            a = [0] * n
            # 第 0 段已取走 sent 个样点。
            sent = rng.randint(0, base[0])
            a[0] = sent
            total = sum(base)
            E = [None] * n
            H = [None] * n
            if rng.random() < 0.5:
                E[1] = rng.randint(0, total)
            x = solve_minimax(a, b, base, total, E, H)
            expected = brute_force(a, b, base, total, E, H)
            if expected is None:
                self.assertIsNone(x)
            else:
                self.assertIsNotNone(x)
                self.assertGreaterEqual(x[0], sent)
                self.assertEqual(
                    max(abs(x[i] - base[i]) for i in range(n)), expected
                )


if __name__ == "__main__":
    unittest.main()
