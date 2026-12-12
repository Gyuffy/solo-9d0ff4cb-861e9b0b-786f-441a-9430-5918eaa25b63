"""scheduler.solve_minimax 的单元测试。"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from scheduler import solve_minimax  # noqa: E402


class SchedulerTests(unittest.TestCase):
    def test_no_constraints_keeps_original(self):
        # 没有开口约束时，原稿静音本身就是 L∞ 最优（偏差 0），总量守恒。
        x = solve_minimax(
            a=[0, 0, 0], b=[10, 10, 10],
            base=[4, 5, 6], total=15,
        )
        self.assertEqual(x, [4, 5, 6])

    def test_deviation_minimax_and_total_preserved(self):
        # 要求第 1 句（P_1 = x0+x1）不早于 12；原稿 4+5=9，必须挪动。
        x = solve_minimax(
            a=[0, 0, 0], b=[10, 10, 10],
            base=[4, 5, 6], total=15,
            E=[None, 12, None],
        )
        self.assertIsNotNone(x)
        self.assertEqual(sum(x), 15)
        self.assertGreaterEqual(x[0] + x[1], 12)
        d = max(abs(x[i] - [4, 5, 6][i]) for i in range(3))
        # d=2 时 x2∈[4,8]，但 P1>=12 且总量 15 迫使 x2<=3，冲突；d=3 才可行。
        self.assertEqual(d, 3)

    def test_cap_bounds_are_respected(self):
        # 第 0 句静音上限 3，但要求 P_0 >= 5 -> 排不开。
        x = solve_minimax(
            a=[0, 0], b=[3, 100],
            base=[2, 8], total=10,
            E=[5, None],
        )
        self.assertIsNone(x)

    def test_latest_constraint(self):
        x = solve_minimax(
            a=[0, 0], b=[100, 100],
            base=[10, 10], total=20,
            H=[3, None],
        )
        self.assertIsNotNone(x)
        self.assertLessEqual(x[0], 3)
        self.assertEqual(sum(x), 20)

    def test_infeasible_total(self):
        # 总量固定为 10，但两段上限之和只有 8。
        x = solve_minimax(
            a=[0, 0], b=[3, 5],
            base=[3, 5], total=10,
        )
        self.assertIsNone(x)

    def test_frozen_variable(self):
        # 第 0 段已取走部分，剩余锁死为 7。
        x = solve_minimax(
            a=[7, 0], b=[7, 20],
            base=[4, 6], total=13,
            E=[None, None],
        )
        self.assertEqual(x, [7, 6])

    def test_fixed_end_position_conflict(self):
        # P_0 必须等于 5，但第 0 段锁死剩余 7 -> 不可行。
        x = solve_minimax(
            a=[7, 0], b=[7, 20],
            base=[4, 6], total=13,
            E=[5, None], H=[5, None],
        )
        self.assertIsNone(x)

    def test_single_sentence(self):
        x = solve_minimax(a=[0], b=[9], base=[5], total=5)
        self.assertEqual(x, [5])
        x = solve_minimax(a=[0], b=[4], base=[5], total=5)
        self.assertIsNone(x)

    def test_chain_constraint_requires_sweeps(self):
        # 末端固定 + 链上传播：只有正向传播会漏掉反向收紧。
        x = solve_minimax(
            a=[0, 0, 0], b=[100, 100, 100],
            base=[10, 10, 10], total=30,
            H=[None, None, 25],  # 末端必须 25，但 total=30 -> 冲突
        )
        self.assertIsNone(x)

    def test_zigzag_path(self):
        # 下界经“前向后向”混合路径传播的场景。
        x = solve_minimax(
            a=[0, 0, 0, 0], b=[100, 100, 100, 100],
            base=[5, 5, 5, 5], total=20,
            E=[None, 14, None, None],
        )
        self.assertIsNotNone(x)
        self.assertGreaterEqual(x[0] + x[1], 14)
        self.assertEqual(sum(x), 20)
        self.assertEqual(
            max(abs(x[i] - 5) for i in range(4)), 2
        )

    def test_empty(self):
        self.assertEqual(solve_minimax([], [], [], 0), [])


if __name__ == "__main__":
    unittest.main()
