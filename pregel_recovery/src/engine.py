"""带迭代边界的图执行器（Pregel/BSP 模型）与两种故障恢复机制。

迭代边界（超步 superstep）语义
-----------------------------
每个超步分两个阶段：

1. produce（边界内）：每个节点读取本超步开始时固定的节点值，沿出边产生
   消息。此阶段任何节点值都不被修改——部分消息已到达也不会影响计算。
2. barrier（边界处）：所有消息按 (目标节点) 聚合（math.fsum 精确求和），
   一次性更新全部节点值，并在此处落盘检查点。

因此“中断时部分消息已到而聚合尚未完成”在结构上不可能污染节点值；
恢复策略要解决的只是**已产生消息如何不重复累计、网络流量如何省下来**。

两种恢复策略
-----------
R1 RollbackSuperstep（整轮恢复）
   边界保存全量节点值快照。崩溃后把节点值回滚到上一边界，整个超步
   重新计算、消息全部重发。计算确定性 + 聚合只在 barrier 发生，保证
   重放不会重复累计；代价是崩溃超步的跨分区消息全部重发。

R2 MessageSegments（保存消息分段后恢复）
   每个源 worker 为每个目标 worker 维护一个只追加的消息段日志
   （segment log），每条消息有全局唯一 id（超步, 源, 序列号）。
   目标 worker 按批 ACK 已持久化偏移；崩溃恢复时只重传偏移之后的段。
   目标侧用 id 去重缓冲，重复投递只丢弃、不参与聚合，从而杜绝重复累计。

所有 I/O 都是模拟的（内存里的“持久化”结构 + 字节数计量），网络同样是
模拟的：逐条计量跨分区消息条数与字节数，并保留真实 wall-clock 计时。
"""
from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 消息与计量
# ---------------------------------------------------------------------------

# 消息固定开销：3 个 8 字节字段（src, dst, payload 各按 double 计）+ 8 字节 id
MSG_FIXED_BYTES = 32
# 检查点里每个节点的记账字节：节点 id + double 值
SNAPSHOT_BYTES_PER_VERTEX = 16
# 每条消息写入持久段日志的记账字节（消息本体 + 段索引/偏移开销）
LOG_BYTES_PER_MESSAGE = MSG_FIXED_BYTES + 8
# ACK 表每项记账字节
ACK_ENTRY_BYTES = 16
# 每累计多少条远程消息形成一个 ACK 批
ACK_BATCH = 64
# 建模用的单条跨分区消息网络耗时（仅用于建模时间，不影响 wall-clock）
MODEL_NET_SECONDS_PER_MSG = 20e-6


class RecoveryMode(enum.Enum):
    ROLLBACK_SUPERSTEP = "R1"
    MESSAGE_SEGMENTS = "R2"


@dataclass(frozen=True)
class Message:
    """一条跨/本地消息。mid 全局唯一：(超步, 源节点, 序号)。"""

    mid: Tuple[int, int, int]
    src: int
    dst: int
    payload: float

    @property
    def size_bytes(self) -> int:
        return MSG_FIXED_BYTES


@dataclass
class StepMetrics:
    """单个超步的流量与持久化计量。"""

    step: int
    remote_messages: int = 0          # 跨分区消息条数（含重传投递）
    remote_bytes: int = 0             # 跨分区消息字节（含重传投递）
    replay_remote_messages: int = 0   # 崩溃恢复后重传/重发的跨分区条数
    replay_remote_bytes: int = 0
    duplicate_messages: int = 0       # 被去重丢弃的重复消息条数（仅 R2 出现）
    checkpoint_bytes: int = 0         # 本边界写入的检查点字节
    log_bytes: int = 0                # 消息段持久化写入字节（仅 R2）
    ack_bytes: int = 0                # ACK 表记账写入（仅 R2）
    crashed: bool = False             # 本超步是否发生过崩溃
    attempts: int = 1                 # 本超步实际尝试次数


@dataclass
class Metrics:
    """整个作业的累计计量。"""

    steps: List[StepMetrics] = field(default_factory=list)

    def add(self, sm: StepMetrics) -> None:
        self.steps.append(sm)

    def _sum(self, attr: str) -> int:
        return sum(getattr(s, attr) for s in self.steps)

    @property
    def total_remote_messages(self) -> int:
        return self._sum("remote_messages")

    @property
    def total_remote_bytes(self) -> int:
        return self._sum("remote_bytes")

    @property
    def total_replay_messages(self) -> int:
        return self._sum("replay_remote_messages")

    @property
    def total_replay_bytes(self) -> int:
        return self._sum("replay_remote_bytes")

    @property
    def total_duplicate_messages(self) -> int:
        return self._sum("duplicate_messages")

    @property
    def total_checkpoint_bytes(self) -> int:
        return self._sum("checkpoint_bytes")

    @property
    def total_log_bytes(self) -> int:
        return self._sum("log_bytes")

    @property
    def total_ack_bytes(self) -> int:
        return self._sum("ack_bytes")

    @property
    def crash_count(self) -> int:
        return sum(1 for s in self.steps if s.crashed)

    @property
    def modeled_net_seconds(self) -> float:
        """建模网络时间 = 跨分区消息总量 × 单条建模延迟。"""
        return self.total_remote_messages * MODEL_NET_SECONDS_PER_MSG


# ---------------------------------------------------------------------------
# 崩溃注入
# ---------------------------------------------------------------------------

@dataclass
class CrashPlan:
    """确定性崩溃计划：在指定超步、跨分区消息投递达到阈值比例时崩溃。

    阈值按“无崩溃时该超步应有的远程消息总数”的比例给出，模拟
    “中断时部分消息已到而聚合尚未完成”。
    """

    step: int
    remote_threshold_ratio: float = 0.5
    fired: bool = False

    def should_crash(self, step: int, delivered_remote: int,
                     expected_remote: int) -> bool:
        if self.fired or step != self.step:
            return False
        if delivered_remote >= expected_remote * self.remote_threshold_ratio:
            self.fired = True
            return True
        return False


class CrashError(RuntimeError):
    """模拟作业进程崩溃：易失状态丢失，持久化结构保留。"""


# ---------------------------------------------------------------------------
# 计算核：PageRank 式加权聚合
# ---------------------------------------------------------------------------

DAMPING = 0.85


def pagerank_produce(value: float, out_degree: int) -> float:
    """节点把自身值按出边均分发出。"""
    return value / out_degree


def pagerank_aggregate(incoming_sum: float, n: int) -> float:
    """边界聚合更新：PR(v) = (1-d)/n + d * Σ 入消息。"""
    return (1.0 - DAMPING) / n + DAMPING * incoming_sum


# ---------------------------------------------------------------------------
# 执行器基类
# ---------------------------------------------------------------------------

class Executor:
    """BSP 图执行器。R1/R2 共用 produce/barrier 核，差异在消息持久化与恢复。"""

    def __init__(
        self,
        adj: Sequence[Sequence[int]],
        owner: Sequence[int],
        num_partitions: int,
        mode: RecoveryMode,
        crash_plan: Optional[CrashPlan] = None,
    ) -> None:
        self.adj = adj
        self.n = len(adj)
        self.owner = list(owner)
        self.k = num_partitions
        self.mode = mode
        self.crash_plan = crash_plan
        self.metrics = Metrics()

        # 每个分区持有哪些节点（消息路由与 worker 视角用）
        self.workers: List[List[int]] = [[] for _ in range(self.k)]
        for v in range(self.n):
            self.workers[self.owner[v]].append(v)
        for w in self.workers:
            w.sort()

        # 节点值：超步开始时固定，barrier 处统一替换
        self.value: List[float] = [1.0 / self.n] * self.n
        # 每轮历史，便于逐轮核对
        self.history: List[List[float]] = [list(self.value)]

        # 崩溃恢复后，崩溃超步预期的远程消息总数（由 driver 预算后注入）
        self._expected_remote: Dict[int, int] = {}

    # ---- 公共工具 ---------------------------------------------------------

    def set_expected_remote(self, step: int, count: int) -> None:
        self._expected_remote[step] = count

    def snapshot(self) -> List[float]:
        """边界检查点：全量节点值（模拟持久化，计量字节数）。"""
        return list(self.value)

    def _snapshot_bytes(self) -> int:
        return self.n * SNAPSHOT_BYTES_PER_VERTEX

    def _inbox_from_messages(
        self, messages: Sequence[Message]
    ) -> List[List[float]]:
        """barrier 处按目标节点聚合。使用 fsum 保证不同投递顺序下结果一致。"""
        per_vertex: List[List[float]] = [[] for _ in range(self.n)]
        for msg in messages:
            per_vertex[msg.dst].append(msg.payload)
        return [math.fsum(bucket) for bucket in per_vertex]

    def run(
        self,
        num_steps: int,
        repartition_at: Optional[Callable[[int], Optional[Sequence[int]]]] = None,
    ) -> Metrics:
        """运行 ``num_steps`` 个超步。

        ``repartition_at(step)`` 在第 step 个超步的**边界之后**返回新 owner
        （迭代边界是唯一允许调整分区的位置），返回 None 表示不调整。
        """
        for step in range(num_steps):
            self.run_step(step)
            if repartition_at is not None:
                new_owner = repartition_at(step)
                if new_owner is not None:
                    self._repartition(list(new_owner))
        return self.metrics

    def _repartition(self, new_owner: Sequence[int]) -> None:
        """在迭代边界调整分区：只改归属，节点值随检查点天然可迁移。"""
        self.owner = list(new_owner)
        self.workers = [[] for _ in range(self.k)]
        for v in range(self.n):
            self.workers[self.owner[v]].append(v)
        for w in self.workers:
            w.sort()

    # ---- 由子类实现 -------------------------------------------------------

    def run_step(self, step: int) -> StepMetrics:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# R1：整轮恢复
# ---------------------------------------------------------------------------

class RollbackExecutor(Executor):
    """边界快照 + 崩溃整轮重算。"""

    def run_step(self, step: int) -> StepMetrics:
        sm = StepMetrics(step=step)
        attempts = 0
        replaying = False
        while True:  # 崩溃后回到上一边界重试，直到本超步完整完成
            attempts += 1
            checkpoint = self.snapshot()  # 从上一边界恢复的依据
            sm.checkpoint_bytes = self._snapshot_bytes()
            try:
                messages, remote_sent = self._produce(step, sm, replaying)
                # ---- barrier：统一聚合、更新（部分到达的消息从未接触 value）
                inbox_sum = self._inbox_from_messages(messages)
                self.value = [
                    pagerank_aggregate(inbox_sum[v], self.n)
                    for v in range(self.n)
                ]
                self.history.append(list(self.value))
                sm.attempts = attempts
                self.metrics.add(sm)
                return sm
            except CrashError:
                sm.crashed = True
                # 易失状态回滚：消息清空、节点值回到边界快照
                self.value = list(checkpoint)
                replaying = True

    def _produce(
        self, step: int, sm: StepMetrics, replaying: bool
    ) -> Tuple[List[Message], int]:
        messages: List[Message] = []
        remote_sent = 0
        for u in range(self.n):
            share = pagerank_produce(self.value[u], len(self.adj[u]))
            for seq, v in enumerate(self.adj[u]):
                msg = Message(mid=(step, u, seq), src=u, dst=v, payload=share)
                messages.append(msg)
                if self.owner[u] != self.owner[v]:
                    remote_sent += 1
                    sm.remote_messages += 1
                    sm.remote_bytes += msg.size_bytes
                    # replaying 为 True 说明本超步已经崩过，当前是重放轮
                    if replaying:
                        sm.replay_remote_messages += 1
                        sm.replay_remote_bytes += msg.size_bytes
                    if self.crash_plan is not None:
                        expected = self._expected_remote.get(step, 1 << 30)
                        if self.crash_plan.should_crash(
                            step, remote_sent, expected
                        ):
                            raise CrashError(
                                f"step {step}: 已投递 {remote_sent} 条"
                                f"跨分区消息后崩溃（聚合尚未开始）"
                            )
        return messages, remote_sent


# ---------------------------------------------------------------------------
# R2：消息分段保存 + 偏移 ACK + 去重
# ---------------------------------------------------------------------------

class SegmentExecutor(Executor):
    """消息分段持久化，崩溃后按 ACK 偏移选择性重传，目标侧去重。"""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # 持久化状态（模拟落盘，崩溃不丢失），按超步隔离
        # segment[(step, src_w, dst_w)] = [Message, ...]
        self.segment: Dict[Tuple[int, int, int], List[Message]] = {}
        # 目标 worker 对每个源流的已 ACK 偏移（条数）
        self.ack: Dict[Tuple[int, int, int], int] = {}
        # 目标侧已投递消息的去重账本：dst_w -> set(mid)，持久化，崩溃保留
        self.delivered_ids: List[set] = [set() for _ in range(self.k)]
        # 已完成 produce 并落盘的 (step, src_w)，持久化，崩溃后不重算
        self.produced: set = set()
        # 每个目标 worker 本超步已收集、去重后的消息（易失）
        self.inbox: List[List[Message]] = [[] for _ in range(self.k)]
        self._replaying = False
        self._reset_ephemeral(0)

    def _reset_ephemeral(self, step: int) -> None:
        """崩溃后重建易失状态；持久化的 segment/ack/delivered/produced 保留。"""
        self._cur_step = step
        self._remote_sent = 0
        for w in range(self.k):
            self.inbox[w] = []
        # delivered_ids 是持久去重账本，只在进入新超步的边界处清理
        if step != getattr(self, "_acked_step", -1):
            self.delivered_ids = [set() for _ in range(self.k)]

    def run_step(self, step: int) -> StepMetrics:
        sm = StepMetrics(step=step)
        sm.checkpoint_bytes = self._snapshot_bytes()
        self._reset_ephemeral(step)
        self._replaying = False

        # 阶段一：每个源 worker 计算并把消息写入分段日志。
        # produced 是持久标记：崩溃恢复后已落盘的 worker 不重算、不重写。
        for src_w in range(self.k):
            if (step, src_w) not in self.produced:
                self._produce_worker(step, src_w, sm)
                self.produced.add((step, src_w))

        # 阶段二：把所有分段投递给目标 worker；崩溃则按 ACK 偏移重传。
        while not self._barrier_ready():
            try:
                for key, log in list(self.segment.items()):
                    st, src_w, dst_w = key
                    if st != step:
                        continue
                    if self.ack.get(key, 0) >= len(log):
                        continue
                    self._send_segment(step, src_w, dst_w, log, sm)
            except CrashError:
                sm.crashed = True
                self._replaying = True
                # 易失收件箱重建；已投递消息的 mid 账本在持久存储中保留
                self._rebuild_inboxes_after_crash(step)
                continue

        # barrier：去重后的消息统一聚合
        all_messages = [m for w in range(self.k) for m in self.inbox[w]]
        inbox_sum = self._inbox_from_messages(all_messages)
        self.value = [
            pagerank_aggregate(inbox_sum[v], self.n) for v in range(self.n)
        ]
        self.history.append(list(self.value))

        # 边界：分段与 ACK 按超步滚动清理，检查点已在开头计量
        self._acked_step = step
        self.segment = {k: v for k, v in self.segment.items() if k[0] != step}
        self.ack = {k: v for k, v in self.ack.items() if k[0] != step}
        self.produced = {k for k in self.produced if k[0] != step}
        sm.attempts = 1 if not sm.crashed else 2
        self.metrics.add(sm)
        return sm

    def _produce_worker(self, step: int, src_w: int, sm: StepMetrics) -> None:
        """源 worker 产生消息并持久化到只追加分段日志（本地/远程统一通道）。"""
        for u in self.workers[src_w]:
            share = pagerank_produce(self.value[u], len(self.adj[u]))
            for seq, v in enumerate(self.adj[u]):
                msg = Message(mid=(step, u, seq), src=u, dst=v, payload=share)
                dst_w = self.owner[v]
                key = (step, src_w, dst_w)
                self.segment.setdefault(key, []).append(msg)
                sm.log_bytes += LOG_BYTES_PER_MESSAGE

    def _rebuild_inboxes_after_crash(self, step: int) -> None:
        """崩溃后从持久去重账本重建各 worker 的易失收件箱。

        已投递过的消息其 mid 都在持久账本 delivered_ids 里（崩溃不丢），
        但消息本体只存在于分段日志中。因此扫描本超步全部分段，把“曾经
        投递成功”的消息重新取回收件箱——这样重传时它们被去重丢弃也不会
        从聚合中丢失；崩溃瞬间在途、从未入账本的那条不在其中，会在重传
        时作为新消息正常插入。全程不走网络、不重复计量流量。
        """
        for w in range(self.k):
            self.inbox[w] = []
        # 重新统计“崩溃前已远程投递”的条数，用于阈值判断的连续性
        self._remote_sent = 0
        for (st, src_w, dst_w), log in self.segment.items():
            if st != step:
                continue
            for msg in log:
                if msg.mid in self.delivered_ids[dst_w]:
                    self.inbox[dst_w].append(msg)
                    if src_w != dst_w:
                        self._remote_sent += 1

    def _send_segment(
        self,
        step: int,
        src_w: int,
        dst_w: int,
        log: Sequence[Message],
        sm: StepMetrics,
    ) -> None:
        """按 ACK 偏移把一个分段投递给目标 worker，模拟中途崩溃。"""
        key = (step, src_w, dst_w)
        offset = self.ack.get(key, 0)
        pending_since_batch = 0
        for idx in range(offset, len(log)):
            msg = log[idx]
            if src_w != dst_w:
                # 只有跨 worker 的分段走网络、计流量
                self._remote_sent += 1
                sm.remote_messages += 1
                sm.remote_bytes += msg.size_bytes
                # _replaying 表示本超步已崩过，当前投递属于重传
                if self._replaying:
                    sm.replay_remote_messages += 1
                    sm.replay_remote_bytes += msg.size_bytes

                if self.crash_plan is not None:
                    expected = self._expected_remote.get(step, 1 << 30)
                    if self.crash_plan.should_crash(
                        step, self._remote_sent, expected
                    ):
                        # 崩溃：当前批未 ACK，已写入 segment 的数据不丢
                        sm.ack_bytes += ACK_ENTRY_BYTES
                        raise CrashError(
                            f"step {step}: 分段 {src_w}->{dst_w} 投递到"
                            f" {self._remote_sent}/{expected} 时崩溃"
                        )

            # 目标侧去重：重复 mid 直接丢弃，绝不参与聚合
            if msg.mid in self.delivered_ids[dst_w]:
                sm.duplicate_messages += 1
            else:
                self.delivered_ids[dst_w].add(msg.mid)
                self.inbox[dst_w].append(msg)

            pending_since_batch += 1
            if pending_since_batch >= ACK_BATCH:
                # 批持久化：推进 ACK 偏移（崩溃不丢失）
                self.ack[key] = idx + 1
                sm.ack_bytes += ACK_ENTRY_BYTES
                pending_since_batch = 0

        if pending_since_batch > 0:
            self.ack[key] = len(log)
            sm.ack_bytes += ACK_ENTRY_BYTES

    def _barrier_ready(self) -> bool:
        """所有分段都已 ACK 到末尾才允许越过迭代边界。"""
        for key, log in self.segment.items():
            if key[0] != self._cur_step:
                continue
            if self.ack.get(key, 0) < len(log):
                return False
        return True
