"""核心排程算法（纯标准库，可独立测试）。

模型
----
设第 i 句（0 起）调整后的句前静音为 x_i 个样点，前缀和
P_i = x_0 + ... + x_i。已知：

* 每句静音的可行区间 a_i <= x_i <= b_i；
* 舞监给定的开口时间约束 E_i <= P_i <= H_i（缺省为 None）；
* 静音总量守恒 P_{n-1} = total（保持总长，PCM 长度本身不变）。

目标：在所有约束下，最小化 max_i |x_i - base_i|，即各处静音长度与
原稿的最大绝对偏差（Chebyshev / L∞ 最优）。

判定给定偏差上界 d 是否可行，是一个带上下界的差分约束系统：

    a_i <= P_i - P_{i-1} <= b_i        （P_{-1} = 0）
    max(E_i, base_i-d) <= P_i <= min(H_i, base_i+d)
    P_{n-1} = total

约束图中所有前向边权重非负、后向边权重非正，通过交替的正向/反向
传播把每个 P_i 的最紧上下界 L_i/U_i 求出来（最坏 O(n^2)，句数下
很快），再对整数 d 二分搜索得到最小最大偏差，并用贪心构造一组解。
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple


def _feasible(
    a: Sequence[int],
    b: Sequence[int],
    base: Sequence[int],
    total: int,
    d: int,
    E: Sequence[Optional[int]],
    H: Sequence[Optional[int]],
) -> Tuple[bool, List[int], List[int]]:
    """判断偏差上界 d 下是否存在可行解，返回 (可行, 下界表, 上界表)。

    前缀和 P_i 自身只受开口时间 [E_i, H_i] 约束；偏差窗口
    [base_i-d, base_i+d] 与静音区间 [a_i, b_i] 都作用在“段”
    x_i = P_i - P_{i-1} 上，通过相邻差边传播，不能直接套到 P_i。
    """
    n = len(a)
    # 扩展数组 Q[0..n]：Q[0] = P_{-1} = 0（固定虚拟起点），Q[i+1] = P_i。
    # 末端 P_{n-1} = total（静音总量守恒），直接钉死其窗口。
    lo = [0] * (n + 1)
    hi = [0] * (n + 1)
    for i in range(n):
        lo[i + 1] = E[i] if E[i] is not None else 0
        hi[i + 1] = H[i] if H[i] is not None else total
    lo[n] = max(lo[n], total)
    hi[n] = min(hi[n], total)
    if lo[n] > hi[n]:
        return False, lo[1:], hi[1:]

    # 差分约束传播，边 Q[i+1] - Q[i] = x_i，且
    #   x_i ∈ [max(a_i, base_i-d), min(b_i, base_i+d)] = [ea_i, eb_i]
    # 即两条不等式 Q[i+1] <= Q[i]+eb_i 与 Q[i] <= Q[i+1]-ea_i。
    # 下界沿“正号边”正向传播、上界沿“负号边”反向传播；为支持任意
    # 折返路径，四个方向都做松弛直到不动点。
    ea = [max(a[i], base[i] - d) for i in range(n)]
    eb = [min(b[i], base[i] + d) for i in range(n)]
    if any(ea[i] > eb[i] for i in range(n)):
        return False, lo[1:], hi[1:]

    while True:
        changed = False
        # 正向：下界用 ea 往下推，上界用 eb 往下推。
        for i in range(n):
            new_lo = max(lo[i + 1], lo[i] + ea[i])
            new_hi = min(hi[i + 1], hi[i] + eb[i])
            if new_lo > new_hi:
                return False, lo[1:], hi[1:]
            if (new_lo, new_hi) != (lo[i + 1], hi[i + 1]):
                lo[i + 1], hi[i + 1] = new_lo, new_hi
                changed = True
        # 反向：由 Q[i+1] 收紧 Q[i]。
        for i in range(n - 1, -1, -1):
            new_lo = max(lo[i], lo[i + 1] - eb[i])
            new_hi = min(hi[i], hi[i + 1] - ea[i])
            if new_lo > new_hi:
                return False, lo[1:], hi[1:]
            if (new_lo, new_hi) != (lo[i], hi[i]):
                lo[i], hi[i] = new_lo, new_hi
                changed = True

        if not changed:
            break

    return True, lo[1:], hi[1:]


def solve_minimax(
    a: Sequence[int],
    b: Sequence[int],
    base: Sequence[int],
    total: int,
    E: Optional[Sequence[Optional[int]]] = None,
    H: Optional[Sequence[Optional[int]]] = None,
) -> Optional[List[int]]:
    """求 L∞ 最优的各段静音长度；约束排不开时返回 None。

    参数
    ----
    a, b : 每段静音的最小/最大可行长度（样点）。
    base : 原稿静音长度，优化目标的参照值。
    total: 静音总样点数（必须守恒）。
    E, H : 每句开口时间（前缀和 P_i）的最早/最晚约束，None 表示无约束。
    """
    n = len(a)
    if n == 0:
        return []
    if E is None:
        E = [None] * n
    if H is None:
        H = [None] * n
    if len(b) != n or len(base) != n or len(E) != n or len(H) != n:
        raise ValueError("a/b/base/E/H 长度必须一致")
    if any(x < 0 for x in a) or any(bb < aa for aa, bb in zip(a, b)):
        raise ValueError("非法的静音区间 [a, b]")
    if total < 0:
        raise ValueError("total 不能为负")

    # d 的最大可能值：放宽到各段自身区间尽头。
    d_max = max(
        max(base[i] - a[i], b[i] - base[i]) for i in range(n)
    )
    ok, lo, hi = _feasible(a, b, base, total, d_max, E, H)
    if not ok:
        return None  # 结构性不可行（区间/开口约束/总量本身就排不开）

    # 二分最小可行 d（全部为整数样点）。
    low_d, high_d = 0, d_max
    while low_d < high_d:
        mid = (low_d + high_d) // 2
        ok_mid, _, _ = _feasible(a, b, base, total, mid, E, H)
        if ok_mid:
            high_d = mid
        else:
            low_d = mid + 1

    _, lo, hi = _feasible(a, b, base, total, low_d, E, H)

    # 构造可行前缀和：不动点窗口 [lo_i, hi_i] 已同时吸收自身约束、
    # 相邻差区间 [a,b] 与两个固定端（P_{-1}=0、P_n=total）的全部
    # 传播结果，因此逐位取窗口下界 lo_i 必然满足相邻差区间并到达 total。
    prefix: List[int] = list(lo)
    result = [prefix[0]]
    result.extend(prefix[i] - prefix[i - 1] for i in range(1, n))
    if (
        sum(result) != total
        or any(not a[i] <= result[i] <= b[i] for i in range(n))
        or any(not lo[i] <= prefix[i] <= hi[i] for i in range(n))
    ):
        return None
    return result
