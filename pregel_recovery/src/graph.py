"""稀疏图生成与两种分区方式。

生成一张带高出度 hub 节点的合成稀疏图（Barabasi-Albert 式优先连接 +
额外 hub 边），并提供两种分区：

1. hash   : 节点 id 取模分区（基线，不考虑边的局部性）
2. greedy : 边割最小化的贪心平衡分区（按度数顺序放置，邻居在哪个分区多
            就放哪个，同时用容量上限保持分区负载均衡）

所有数据结构只使用标准库，且全部确定性可复现。
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

EdgeList = List[Tuple[int, int]]


def generate_sparse_graph(
    n: int = 2400,
    m: int = 3,
    hub_count: int = 4,
    hub_extra_out: int = 1500,
    seed: int = 20261205,
    communities: int = 4,
    cross_community_ratio: float = 0.06,
) -> EdgeList:
    """生成带显式社区结构与高出度 hub 的有向稀疏图（无重边、无自环）。

    结构：
      1. 节点均分到 ``communities`` 个社区；
      2. 每个社区内部做 Barabasi-Albert 式优先连接（幂律度分布、强社区
         内聚）；
      3. 少量跨社区边（``cross_community_ratio`` 比例）模拟社区间联系；
      4. ``hub_count`` 个 hub 各追加大量出边：约 2/3 在本社区、1/3 随机
         跨社区——hash 分区与社区边界错位时这些边几乎全是跨分区消息，
         而贪心分区对齐社区后大部分变成本地消息；
      5. 补齐无出边节点。
    """
    rng = random.Random(seed)
    edges: set = set()

    # ---- 1. 社区划分（连续区间，仅用于生成；执行器看不到这个标签） --------
    bounds = [round(n * c / communities) for c in range(communities + 1)]
    bounds[-1] = n
    comm_of = [0] * n
    for c in range(communities):
        for v in range(bounds[c], bounds[c + 1]):
            comm_of[v] = c
    members = [
        list(range(bounds[c], bounds[c + 1])) for c in range(communities)
    ]

    # ---- 2. 社区内 BA 优先连接 ---------------------------------------------
    for c in range(communities):
        nodes = members[c]
        pool: List[int] = []
        # 社区种子：前 m+1 个节点连成小完全图
        seed_nodes = nodes[: m + 1]
        for u in seed_nodes:
            for v in seed_nodes:
                if u != v:
                    edges.add((u, v))
            pool.extend([u] * m)
        for new_node in nodes[m + 1:]:
            picked: set = set()
            while len(picked) < m:
                cand = pool[rng.randrange(len(pool))]
                if cand != new_node:
                    picked.add(cand)
            for cand in picked:
                edges.add((new_node, cand))
                pool.append(cand)
                pool.append(new_node)

    # ---- 3. 稀疏跨社区边 ---------------------------------------------------
    target_cross = int(len(edges) * cross_community_ratio)
    added = 0
    attempts = 0
    while added < target_cross and attempts < target_cross * 20:
        attempts += 1
        u = rng.randrange(n)
        v = rng.randrange(n)
        if u != v and comm_of[u] != comm_of[v] and (u, v) not in edges:
            edges.add((u, v))
            added += 1

    # ---- 4. 高出度 hub -----------------------------------------------------
    # hub 固定为图中前 hub_count 个社区的首节点（节点 0、n/C、2n/C、…），
    # 天然是各社区内初始度最高的节点，也便于统计代码定位
    hubs = [members[c][0] for c in range(min(hub_count, communities))]
    for h in hubs:
        hc = comm_of[h]
        local_pool = [v for v in members[hc] if v != h]
        remote_pool = [v for v in range(n) if comm_of[v] != hc and v != h]
        local_take = int(hub_extra_out * 2 / 3)
        remote_take = hub_extra_out - local_take
        for dst in rng.sample(local_pool, min(local_take, len(local_pool))):
            edges.add((h, dst))
        for dst in rng.sample(remote_pool, min(remote_take, len(remote_pool))):
            edges.add((h, dst))

    # ---- 5. 保证无孤立出度节点 ---------------------------------------------
    has_out = {u for u, _ in edges}
    for u in range(n):
        if u not in has_out:
            v = rng.randrange(n)
            while v == u:
                v = rng.randrange(n)
            edges.add((u, v))

    return sorted(edges)


def save_edges(path: str, edges: EdgeList) -> None:
    """把边列表写成 TSV（每行 ``src\\tdst``）。"""
    with open(path, "w", encoding="utf-8") as f:
        for u, v in edges:
            f.write(f"{u}\t{v}\n")


def load_edges(path: str) -> EdgeList:
    """读取 TSV 边列表。"""
    edges: EdgeList = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            u, v = line.split("\t")
            edges.append((int(u), int(v)))
    return edges


def build_adjacency(edges: Sequence[Tuple[int, int]], n: int) -> List[List[int]]:
    """构造出边邻接表。"""
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    for lst in adj:
        lst.sort()
    return adj


def hash_partition(n: int, k: int) -> List[int]:
    """按节点 id 取模的哈希分区，返回 owner[node] -> 分区号。"""
    return [v % k for v in range(n)]


def greedy_partition(
    edges: Sequence[Tuple[int, int]],
    n: int,
    k: int,
    seeds: Optional[Sequence[int]] = None,
) -> List[int]:
    """边割最小化的贪心平衡分区。

    流程：
      1. 若给出 ``seeds``（通常是各社区的 hub），先把前 k 个 seed 每分区
         预置一个，作为社区凝聚的锚点；不给则从空状态开始。
      2. 其余节点按总度数（出度+入度）降序处理，统计已放置邻居在各分区
         的数量，选择邻居最多的分区；并列时选负载最小、再并列选编号最小
         （确定性）。
      3. 每个分区有 ``ceil(n/k)*1.05`` 的软容量上限，超载分区不参与选择，
         保证负载均衡。
    """
    undirected: List[List[int]] = [[] for _ in range(n)]
    out_deg = [0] * n
    in_deg = [0] * n
    for u, v in edges:
        undirected[u].append(v)
        undirected[v].append(u)
        out_deg[u] += 1
        in_deg[v] += 1

    order = sorted(
        range(n),
        key=lambda x: (-(out_deg[x] + in_deg[x]), x),
    )

    capacity = math.ceil(n / k) + max(1, math.ceil(n / k * 0.05))
    owner = [-1] * n
    load = [0] * k

    # ---- 1. hub 锚点预置 ---------------------------------------------------
    if seeds:
        for p, s in enumerate(list(seeds)[:k]):
            owner[s] = p
            load[p] += 1

    # ---- 2. 度数降序贪心放置 ----------------------------------------------
    for u in order:
        if owner[u] >= 0:
            continue
        neighbor_votes: Counter = Counter()
        for nb in undirected[u]:
            if owner[nb] >= 0:
                neighbor_votes[owner[nb]] += 1

        best_p, best_key = -1, None
        for p in range(k):
            if load[p] >= capacity:
                continue
            key = (neighbor_votes.get(p, 0), -load[p], -p)
            if best_key is None or key > best_key:
                best_key, best_p = key, p
        if best_p < 0:  # 理论上不会发生：容量留有 5% 余量
            best_p = min(range(k), key=lambda p: (load[p], p))
        owner[u] = best_p
        load[best_p] += 1

    return owner


def count_remote_edges(
    edges: Sequence[Tuple[int, int]], owner: Sequence[int]
) -> int:
    """统计跨分区边数（即每个超步产生的跨分区消息条数基线）。"""
    return sum(1 for u, v in edges if owner[u] != owner[v])


def hub_nodes(n: int, hub_count: int = 4, communities: int = 4) -> List[int]:
    """与 generate_sparse_graph 一致的 hub 节点 id 列表。"""
    bounds = [round(n * c / communities) for c in range(communities + 1)]
    bounds[-1] = n
    return [bounds[c] for c in range(min(hub_count, communities))]


def partition_stats(
    edges: Sequence[Tuple[int, int]],
    n: int,
    k: int,
    owner: Sequence[int],
    hubs: Sequence[int] = (0, 1, 2, 3),
) -> Dict[str, object]:
    """汇总一个分区方案的负载与边割统计。"""
    loads = [0] * k
    for v in range(n):
        loads[owner[v]] += 1
    remote = count_remote_edges(edges, owner)
    total = len(edges)
    # 每个 hub 的跨分区出边数
    hub_cross: Dict[int, int] = {}
    out_adj = build_adjacency(edges, n)
    for h in hubs:
        hub_cross[h] = sum(1 for v in out_adj[h] if owner[h] != owner[v])
    return {
        "loads": loads,
        "remote_edges": remote,
        "total_edges": total,
        "remote_ratio": remote / total,
        "hub_remote_out_edges": hub_cross,
    }
