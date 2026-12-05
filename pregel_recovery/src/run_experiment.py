"""实验驱动：在真实稀疏图上对比两种分区 × 两种恢复方式。

用法（在项目根目录）：
    python3 -I src/run_experiment.py            # 生成图并跑全部实验
    python3 -I src/run_experiment.py --reuse    # 复用已生成的图文件

输出：
    data/graph.tsv                 稀疏图边表
    results/results.json           全部结构化指标
    results/per_round_check.csv    每轮节点值核对（最大绝对误差）
    results/report.md              中文对比报告
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from graph import (
    build_adjacency,
    count_remote_edges,
    generate_sparse_graph,
    greedy_partition,
    hash_partition,
    hub_nodes,
    load_edges,
    partition_stats,
    save_edges,
)
from engine import (
    CrashPlan,
    Executor,
    Metrics,
    RecoveryMode,
    RollbackExecutor,
    SegmentExecutor,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

N = 2400
K = 4
NUM_STEPS = 10
CRASH_STEP = 7
CRASH_RATIO = 0.5
REPARTITION_AFTER_STEP = 4
TIMING_REPEATS = 5
VERIFY_TOL = 1e-12


# ---------------------------------------------------------------------------
# 构造与工具
# ---------------------------------------------------------------------------

def make_executor(
    mode: RecoveryMode,
    adj: Sequence[Sequence[int]],
    owner: Sequence[int],
    crash_plan: Optional[CrashPlan],
) -> Executor:
    cls = (
        RollbackExecutor
        if mode is RecoveryMode.ROLLBACK_SUPERSTEP
        else SegmentExecutor
    )
    return cls(adj, owner, K, mode, crash_plan)


def expected_remote_per_step(
    adj: Sequence[Sequence[int]], owner: Sequence[int]
) -> int:
    """给定分区下，一个超步的跨分区消息总数（每轮结构相同）。"""
    return sum(
        1 for u in range(len(adj)) for v in adj[u] if owner[u] != owner[v]
    )


def run_once(
    mode: RecoveryMode,
    adj: Sequence[Sequence[int]],
    owner: List[int],
    crash_plan: Optional[CrashPlan] = None,
    repartition_owner: Optional[Sequence[int]] = None,
) -> Executor:
    """执行一次完整作业并返回执行器（含历史值与计量）。"""
    ex = make_executor(mode, adj, owner, crash_plan)

    # 为崩溃阈值判断预注每轮预期远程消息数（重分区后按新归属更新）
    ex.set_expected_remote(0, expected_remote_per_step(adj, owner))

    def repartition_at(step: int):
        if repartition_owner is None:
            return None
        if step == REPARTITION_AFTER_STEP:
            new_owner = list(repartition_owner)
            for s in range(step + 1, NUM_STEPS):
                ex.set_expected_remote(s, expected_remote_per_step(adj, new_owner))
            return new_owner
        return None

    for step in range(NUM_STEPS):
        ex.set_expected_remote(step, expected_remote_per_step(adj, ex.owner))
        ex.run_step(step)
        new_owner = repartition_at(step)
        if new_owner is not None:
            ex._repartition(new_owner)
    return ex


def max_abs_diff(a: Sequence[float], b: Sequence[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


def verify_history(
    name: str, history: List[List[float]], reference: List[List[float]]
) -> List[Dict[str, object]]:
    """逐轮核对节点值，返回每轮最大绝对误差记录。"""
    rows = []
    assert len(history) == len(reference), f"{name}: 超步数不一致"
    for r, (got, ref) in enumerate(zip(history, reference)):
        diff = max_abs_diff(got, ref)
        checksum = sum(got)
        rows.append(
            {
                "config": name,
                "round": r,
                "max_abs_diff": diff,
                "within_tol": diff <= VERIFY_TOL,
                "value_sum": checksum,
            }
        )
    return rows


def metrics_snapshot(m: Metrics) -> Dict[str, object]:
    return {
        "total_remote_messages": m.total_remote_messages,
        "total_remote_bytes": m.total_remote_bytes,
        "total_replay_messages": m.total_replay_messages,
        "total_replay_bytes": m.total_replay_bytes,
        "total_duplicate_messages": m.total_duplicate_messages,
        "total_checkpoint_bytes": m.total_checkpoint_bytes,
        "total_log_bytes": m.total_log_bytes,
        "total_ack_bytes": m.total_ack_bytes,
        "crash_count": m.crash_count,
        "modeled_net_seconds": round(m.modeled_net_seconds, 4),
        "per_step": [asdict(s) for s in m.steps],
    }


def timed_run(fn, repeats: int) -> Tuple[float, List[float]]:
    """重复执行返回中位 wall-clock 秒（fn 返回的结果只取最后一次）。"""
    timings = []
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        timings.append(time.perf_counter() - t0)
    return statistics.median(timings), timings


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", action="store_true", help="复用已有图文件")
    args = parser.parse_args()

    DATA.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    graph_path = DATA / "graph.tsv"

    if args.reuse and graph_path.exists():
        edges = load_edges(str(graph_path))
        n = max(max(u, v) for u, v in edges) + 1
    else:
        edges = generate_sparse_graph(n=N)
        save_edges(str(graph_path), edges)
        n = N

    adj = build_adjacency(edges, n)
    owner_hash = hash_partition(n, K)
    hubs = hub_nodes(n)
    owner_greedy = greedy_partition(edges, n, K, seeds=hubs)

    print(f"图: {n} 节点, {len(edges)} 条边, 平均出度 {len(edges)/n:.2f}")

    # ---- 分区统计 ---------------------------------------------------------
    part_stats = {
        "hash": partition_stats(edges, n, K, owner_hash, hubs),
        "greedy": partition_stats(edges, n, K, owner_greedy, hubs),
    }
    for name, st in part_stats.items():
        print(
            f"分区 {name:6s} 负载={st['loads']} "
            f"跨分区边={st['remote_edges']} ({st['remote_ratio']:.1%}) "
            f"hub 跨分区出边={st['hub_remote_out_edges']}"
        )

    # ---- 参考运行：单分区、无故障，节点值的“标准答案” ---------------------
    ref_owner = [0] * n
    reference = run_once(
        RecoveryMode.ROLLBACK_SUPERSTEP, adj, ref_owner, None
    ).history

    # ---- 实验配置矩阵 -----------------------------------------------------
    # (名称, 分区方案, 模式, 是否崩溃, 是否在边界重分区)
    configs: List[Tuple[str, str, RecoveryMode, bool, bool]] = [
        ("hash/R1/正常",       "hash",   RecoveryMode.ROLLBACK_SUPERSTEP, False, False),
        ("hash/R2/正常",       "hash",   RecoveryMode.MESSAGE_SEGMENTS,   False, False),
        ("greedy/R1/正常",     "greedy", RecoveryMode.ROLLBACK_SUPERSTEP, False, False),
        ("greedy/R2/正常",     "greedy", RecoveryMode.MESSAGE_SEGMENTS,   False, False),
        ("hash/R1/崩溃",       "hash",   RecoveryMode.ROLLBACK_SUPERSTEP, True,  False),
        ("hash/R2/崩溃",       "hash",   RecoveryMode.MESSAGE_SEGMENTS,   True,  False),
        ("greedy/R1/崩溃",     "greedy", RecoveryMode.ROLLBACK_SUPERSTEP, True,  False),
        ("greedy/R2/崩溃",     "greedy", RecoveryMode.MESSAGE_SEGMENTS,   True,  False),
        ("hash→greedy/R2/重分区", "hash", RecoveryMode.MESSAGE_SEGMENTS, False, True),
    ]

    all_rows: List[Dict[str, object]] = []
    result_json: Dict[str, object] = {
        "graph": {
            "nodes": n,
            "edges": len(edges),
            "avg_out_degree": len(edges) / n,
            "partitions": K,
            "supersteps": NUM_STEPS,
        },
        "partition_stats": part_stats,
        "configs": {},
    }

    for name, scheme, mode, crash, do_repart in configs:
        owner = list(owner_hash if scheme == "hash" else owner_greedy)
        repart_owner = owner_greedy if do_repart else None

        def job():
            cp = CrashPlan(step=CRASH_STEP, remote_threshold_ratio=CRASH_RATIO) if crash else None
            return run_once(mode, adj, owner, cp, repart_owner)

        median_wall, wall_list = timed_run(job, TIMING_REPEATS)
        ex = job()  # 再跑一次取确定性指标与历史（计量与计时运行完全一致）
        rows = verify_history(name, ex.history, reference)
        all_rows.extend(rows)
        ok = all(r["within_tol"] for r in rows)

        snap = metrics_snapshot(ex.metrics)
        snap.update(
            {
                "wall_median_seconds": round(median_wall, 4),
                "wall_all_seconds": [round(t, 4) for t in wall_list],
                "correct": ok,
                "crash_step": CRASH_STEP if crash else None,
            }
        )
        result_json["configs"][name] = snap
        print(
            f"{name:22s} 远程消息={snap['total_remote_messages']:>7} "
            f"重放={snap['total_replay_messages']:>6} "
            f"去重丢弃={snap['total_duplicate_messages']:>5} "
            f"wall中位={median_wall:.4f}s 核对={'通过' if ok else '失败'}"
        )

    # ---- 逐轮核对 CSV -----------------------------------------------------
    csv_path = RESULTS / "per_round_check.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("config,round,max_abs_diff,within_tol,value_sum\n")
        for r in all_rows:
            f.write(
                f"{r['config']},{r['round']},{r['max_abs_diff']:.3e},"
                f"{r['within_tol']},{r['value_sum']:.12f}\n"
            )

    json_path = RESULTS / "results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2)

    write_report(result_json)
    print(f"\n结果已写入: {json_path}\n逐轮核对: {csv_path}\n报告: {RESULTS / 'report.md'}")
    return 0 if all(c["correct"] for c in result_json["configs"].values()) else 1


# ---------------------------------------------------------------------------
# Markdown 报告
# ---------------------------------------------------------------------------

def write_report(data: Dict[str, object]) -> None:
    g = data["graph"]
    ps = data["partition_stats"]
    cfgs: Dict[str, dict] = data["configs"]  # type: ignore[assignment]
    lines: List[str] = []
    add = lines.append

    add("# 带迭代边界的图执行器：分区方式与故障恢复对比实验\n")
    add(
        f"图规模：{g['nodes']} 节点 / {g['edges']} 边，"
        f"平均出度 {g['avg_out_degree']:.2f}；{g['partitions']} 个分区，"
        f"{g['supersteps']} 个超步。计算核为 PageRank 式加权聚合，"
        "消息只在超步边界统一聚合。\n"
    )

    add("## 1. 分区统计（高出度 hub 的跨分区消息效应）\n")
    add("| 分区方案 | 各分区负载 | 跨分区边数 | 跨分区比例 | hub 跨分区出边 |")
    add("|---|---|---|---|---|")
    for name, st in ps.items():
        add(
            f"| {name} | {st['loads']} | {st['remote_edges']} | "
            f"{st['remote_ratio']:.2%} | {st['hub_remote_out_edges']} |"
        )
    add("")

    add("## 2. 无故障时的累计流量与持久化开销\n")
    add("| 配置 | 跨分区消息 | 跨分区字节 | 检查点字节 | 段日志字节 | ACK字节 | wall中位(s) | 建模网络(s) |")
    add("|---|---|---|---|---|---|---|---|")
    for name in ["hash/R1/正常", "hash/R2/正常", "greedy/R1/正常", "greedy/R2/正常"]:
        c = cfgs[name]
        add(
            f"| {name} | {c['total_remote_messages']} | {c['total_remote_bytes']} | "
            f"{c['total_checkpoint_bytes']} | {c['total_log_bytes']} | "
            f"{c['total_ack_bytes']} | {c['wall_median_seconds']} | "
            f"{c['modeled_net_seconds']} |"
        )
    add("")

    add("## 3. 崩溃恢复对比（第 7 超步投递约 50% 跨分区消息时崩溃）\n")
    add("| 配置 | 总跨分区消息 | 重放消息 | 重放字节 | 去重丢弃 | 崩溃次数 | wall中位(s) |")
    add("|---|---|---|---|---|---|---|")
    for name in ["hash/R1/崩溃", "hash/R2/崩溃", "greedy/R1/崩溃", "greedy/R2/崩溃"]:
        c = cfgs[name]
        add(
            f"| {name} | {c['total_remote_messages']} | "
            f"{c['total_replay_messages']} | {c['total_replay_bytes']} | "
            f"{c['total_duplicate_messages']} | {c['crash_count']} | "
            f"{c['wall_median_seconds']} |"
        )
    add("")
    add("### 3.1 崩溃超步（第 8 个超步，索引 7）的流量构成明细\n")
    add("| 配置 | 尝试次数 | 超步远程总量 | 其中重放 | 去重丢弃 | 段日志写入 | ACK记账 |")
    add("|---|---|---|---|---|---|---|")
    for name in ["hash/R1/崩溃", "hash/R2/崩溃", "greedy/R1/崩溃", "greedy/R2/崩溃"]:
        s = cfgs[name]["per_step"][CRASH_STEP]
        add(
            f"| {name} | {s['attempts']} | {s['remote_messages']} | "
            f"{s['replay_remote_messages']} | {s['duplicate_messages']} | "
            f"{s['log_bytes']} | {s['ack_bytes']} |"
        )
    add("")
    h1, h2 = cfgs["hash/R1/崩溃"], cfgs["hash/R2/崩溃"]
    saved = h1["total_replay_messages"] - h2["total_replay_messages"]
    add(
        f"- R1 整轮恢复把崩溃超步的跨分区消息**全部重发**"
        f"（重放 {h1['total_replay_messages']} 条）；R2 消息分段只重传"
        f"未 ACK 的尾部（重放 {h2['total_replay_messages']} 条），"
        f"hash 分区下少传 {saved} 条，重放流量下降 "
        f"{1 - h2['total_replay_messages'] / h1['total_replay_messages']:.0%}。\n"
        f"- R2 重传中 {h2['total_duplicate_messages']} 条被目标侧 mid 去重"
        "丢弃，聚合只发生在边界，**无重复累计**。\n"
        f"- R2 的代价是无故障时也要持久化全量消息段日志"
        f"（10 轮共 {cfgs['hash/R2/正常']['total_log_bytes']} 字节）与 "
        "ACK 偏移表，属于“存储换恢复流量”的权衡。\n"
    )

    add("## 4. 时间对比\n")
    add("| 配置 | wall 中位 (s) | 建模网络时间 (s) |")
    add("|---|---|---|")
    for name, c in cfgs.items():
        add(f"| {name} | {c['wall_median_seconds']} | {c['modeled_net_seconds']} |")
    add(
        "\nwall 时间为单线程模拟器的真实计时（含 Python 对象开销）；"
        "建模网络时间 = 跨分区消息总数 × 20µs/条，反映真实分布式部署中"
        "流量差异主导的时间差。\n"
    )

    add("## 5. 每轮节点值核对\n")
    add("全部配置逐轮与单分区参考运行比对，容差 1e-12，详见 "
        "`per_round_check.csv`。各配置结论：\n")
    for name, c in cfgs.items():
        add(f"- {name}: {'✅ 全部轮次通过' if c['correct'] else '❌ 存在误差超差'}")
    add("")

    add("## 6. 迭代边界调整分区演示（hash → greedy，第 4 超步边界后切换）\n")
    c = cfgs["hash→greedy/R2/重分区"]
    per_step = c["per_step"]
    before = per_step[REPARTITION_AFTER_STEP]["remote_messages"]
    after = per_step[REPARTITION_AFTER_STEP + 1]["remote_messages"]
    add(
        f"- 切换前每轮跨分区消息 {before} 条，切换后首轮降到 {after} 条；"
        f"节点值逐轮核对 {'通过' if c['correct'] else '失败'}，"
        "说明边界快照使分区调整不影响计算正确性。\n"
    )

    (RESULTS / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
