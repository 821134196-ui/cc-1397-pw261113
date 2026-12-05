"""执行器正确性测试：聚焦崩溃恢复的“不重复累计”与分区调整语义。

运行（项目根目录）：
    python3 -I -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from graph import (  # noqa: E402
    build_adjacency,
    count_remote_edges,
    generate_sparse_graph,
    greedy_partition,
    hash_partition,
    hub_nodes,
)
from engine import (  # noqa: E402
    CrashPlan,
    RecoveryMode,
    RollbackExecutor,
    SegmentExecutor,
)


def small_graph():
    # 24 个节点的小图，保证快速且包含 hub
    edges = generate_sparse_graph(n=120, m=2, hub_count=2, hub_extra_out=110)
    adj = build_adjacency(edges, 120)
    return edges, adj


class CorrectnessTests(unittest.TestCase):
    def setUp(self):
        self.edges, self.adj = small_graph()
        self.n = 120
        self.k = 3
        self.steps = 6
        self.owner_hash = hash_partition(self.n, self.k)
        self.hubs = hub_nodes(self.n, hub_count=2)
        self.owner_greedy = greedy_partition(
            self.edges, self.n, self.k, seeds=self.hubs
        )

    def _run(self, mode, owner, crash_plan=None, repart=None):
        cls = (
            RollbackExecutor
            if mode is RecoveryMode.ROLLBACK_SUPERSTEP
            else SegmentExecutor
        )
        ex = cls(self.adj, owner, self.k, mode, crash_plan)
        for s in range(self.steps):
            ex.set_expected_remote(
                s,
                sum(
                    1
                    for u in range(self.n)
                    for v in self.adj[u]
                    if ex.owner[u] != ex.owner[v]
                ),
            )
            ex.run_step(s)
            if repart is not None and s == 2:
                ex._repartition(repart)
        return ex

    def _reference(self):
        # 单分区参考值
        return self._run(RecoveryMode.ROLLBACK_SUPERSTEP, [0] * self.n)

    def test_no_failure_modes_agree_with_reference(self):
        ref = self._reference().history
        for mode in (RecoveryMode.ROLLBACK_SUPERSTEP, RecoveryMode.MESSAGE_SEGMENTS):
            for owner in (self.owner_hash, self.owner_greedy):
                ex = self._run(mode, owner)
                for r, (got, want) in enumerate(zip(ex.history, ref)):
                    diff = max(abs(a - b) for a, b in zip(got, want))
                    self.assertLessEqual(diff, 1e-12, f"{mode} round {r} 误差超差")

    def test_r1_crash_replays_whole_step_but_no_double_count(self):
        ref = self._reference().history
        cp = CrashPlan(step=3, remote_threshold_ratio=0.5)
        ex = self._run(RecoveryMode.ROLLBACK_SUPERSTEP, self.owner_hash, cp)
        # 崩溃确实发生
        self.assertEqual(ex.metrics.crash_count, 1)
        sm = ex.metrics.steps[3]
        normal = ex.metrics.steps[0].remote_messages
        # 首轮投递约一半后崩溃，重放轮整轮重发：
        # 总远程量 ≈ 0.5E + E = 1.5E，重放量恰好为完整一轮 E
        self.assertGreaterEqual(sm.remote_messages, int(normal * 1.4))
        self.assertEqual(sm.replay_remote_messages, normal)
        # 节点值仍然与参考完全一致 → 没有重复累计
        for r, (got, want) in enumerate(zip(ex.history, ref)):
            self.assertLessEqual(
                max(abs(a - b) for a, b in zip(got, want)), 1e-12
            )

    def test_r2_crash_replays_only_unacked_and_dedups(self):
        ref = self._reference().history
        cp = CrashPlan(step=3, remote_threshold_ratio=0.5)
        ex = self._run(RecoveryMode.MESSAGE_SEGMENTS, self.owner_hash, cp)
        self.assertEqual(ex.metrics.crash_count, 1)
        sm = ex.metrics.steps[3]
        normal = ex.metrics.steps[0].remote_messages
        # 重传量显著小于整轮（ACK 批为 64，约一半消息已确认）
        self.assertLess(sm.replay_remote_messages, normal)
        self.assertGreater(sm.replay_remote_messages, 0)
        # 存在被去重丢弃的消息（崩溃时未 ACK 但已投递的那一批）
        self.assertGreater(sm.duplicate_messages, 0)
        # 每次崩溃有 1 条在途消息：已计网络流量、尚未进入投递账本，重传
        # 时作为新消息再计一次流量。因此流量口径下
        # 远程投递总量 - 去重丢弃 = E + 崩溃次数；聚合是否无重复/无丢失
        # 由下面与参考值逐轮一致的断言独立保证。
        in_flight = sm.remote_messages - sm.duplicate_messages - normal
        self.assertEqual(in_flight, ex.metrics.crash_count)
        # 关键断言：去重保证聚合结果与参考一致（无丢失、无重复累计）
        for r, (got, want) in enumerate(zip(ex.history, ref)):
            self.assertLessEqual(
                max(abs(a - b) for a, b in zip(got, want)), 1e-12
            )
        # PageRank 质量守恒：每轮节点值之和恒为 1
        for r, vals in enumerate(ex.history):
            self.assertAlmostEqual(sum(vals), 1.0, places=12, msg=f"round {r}")

    def test_r2_multiple_crashes_same_step_stay_correct(self):
        # 在同一超步连续两次崩溃（第二次阈值更靠后），验证幂等性
        ref = self._reference().history

        class TwoCrashPlan(CrashPlan):
            def __init__(self):
                super().__init__(step=3, remote_threshold_ratio=0.3)
                self.crash_no = 0

            def should_crash(self, step, delivered, expected):
                if step != self.step or self.crash_no >= 2:
                    return False
                ratio = 0.3 if self.crash_no == 0 else 0.7
                if delivered >= expected * ratio:
                    self.fired = True
                    self.crash_no += 1
                    return True
                return False

        plan = TwoCrashPlan()
        ex = self._run(RecoveryMode.MESSAGE_SEGMENTS, self.owner_hash, plan)
        self.assertEqual(plan.crash_no, 2)
        sm = ex.metrics.steps[3]
        normal = ex.metrics.steps[0].remote_messages
        # 两次崩溃各有 1 条在途消息重计流量；无论是否产生去重丢弃，
        # 最终聚合都必须无丢失、无重复（与参考值逐轮一致 + 质量守恒）
        in_flight = sm.remote_messages - sm.duplicate_messages - normal
        self.assertEqual(in_flight, 2)
        for r, (got, want) in enumerate(zip(ex.history, ref)):
            self.assertLessEqual(
                max(abs(a - b) for a, b in zip(got, want)), 1e-12
            )
            self.assertAlmostEqual(sum(got), 1.0, places=12)

    def test_greedy_cuts_fewer_remote_edges_than_hash(self):
        h = count_remote_edges(self.edges, self.owner_hash)
        g = count_remote_edges(self.edges, self.owner_greedy)
        self.assertLess(g, h)

    def test_repartition_at_boundary_keeps_values_correct(self):
        ref = self._reference().history
        ex = self._run(
            RecoveryMode.MESSAGE_SEGMENTS,
            self.owner_hash,
            repart=self.owner_greedy,
        )
        for r, (got, want) in enumerate(zip(ex.history, ref)):
            self.assertLessEqual(
                max(abs(a - b) for a, b in zip(got, want)), 1e-12
            )
        # 重分区后跨分区消息下降
        before = ex.metrics.steps[2].remote_messages
        after = ex.metrics.steps[3].remote_messages
        self.assertLess(after, before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
