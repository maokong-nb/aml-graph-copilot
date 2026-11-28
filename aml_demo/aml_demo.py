# -*- coding: utf-8 -*-
"""
============================================================
反洗钱可疑账户识别 · 完整 Demo（5种结构 + 信任传播评分）
------------------------------------------------------------
数据全部为随机模拟，不涉及任何真实客户信息。
核心：图建模 -> 5种结构检测 -> 信任传播风险评分 -> 可视化
评分框架融合 GNN 邻居聚合 + 区块链信任传播 + 时间新鲜度衰减
============================================================
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


matplotlib.rcParams["font.sans-serif"] = ["SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)
TODAY = datetime(2026, 6, 17)
PATTERN_ORDER = ["资金漏斗", "资金扇出", "环形回路", "中转节点", "紧密团伙"]
PATTERN_STYLE = {
    "资金漏斗": {"color": "#ef4444", "shape": "s", "center": (-3.0, 1.8)},
    "资金扇出": {"color": "#f59e0b", "shape": "^", "center": (0.0, 1.8)},
    "环形回路": {"color": "#3b82f6", "shape": "o", "center": (3.0, 1.8)},
    "中转节点": {"color": "#8b5cf6", "shape": "D", "center": (-2.0, -1.6)},
    "紧密团伙": {"color": "#10b981", "shape": "h", "center": (2.0, -1.6)},
    "正常上下文": {"color": "#94a3b8", "shape": "o"},
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def generate_mock_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """生成带时间戳的模拟交易，并植入五种典型洗钱结构。"""
    accounts: dict[str, dict[str, str]] = {}
    edges: list[tuple[str, str, float, str]] = []

    def add_account(code: str, role: str = "normal", pattern: str = "正常") -> None:
        accounts[code] = {"role": role, "pattern": pattern}

    def days_ago(n: int) -> str:
        return (TODAY - timedelta(days=int(n))).strftime("%Y-%m-%d")

    normal_accounts = [f"N{i:03d}" for i in range(40)]
    for account in normal_accounts:
        add_account(account)

    for _ in range(70):
        src, dst = rng.choice(normal_accounts, size=2, replace=False)
        edges.append(
            (
                src,
                dst,
                float(rng.integers(1, 40)) * 1000,
                days_ago(rng.integers(1, 365)),
            )
        )

    # 模式1：资金漏斗（归集）
    funnel_hub = "F_HUB"
    funnel_collectors = [f"F_COL{i}" for i in range(3)]
    add_account(funnel_hub, "suspicious", "资金漏斗")
    for collector in funnel_collectors:
        add_account(collector, "suspicious", "资金漏斗")

    for feeder in rng.choice(normal_accounts, size=10, replace=False):
        collector = rng.choice(funnel_collectors)
        edges.append(
            (
                feeder,
                collector,
                float(rng.integers(40, 90)) * 1000,
                days_ago(rng.integers(1, 40)),
            )
        )
    for collector in funnel_collectors:
        edges.append(
            (
                collector,
                funnel_hub,
                float(rng.integers(150, 280)) * 1000,
                days_ago(rng.integers(1, 30)),
            )
        )

    # 模式2：资金扇出（拆分）
    fanout_src = "D_SRC"
    add_account(fanout_src, "suspicious", "资金扇出")
    for i in range(8):
        target = f"D_T{i}"
        add_account(target, "suspicious", "资金扇出")
        edges.append(
            (
                fanout_src,
                target,
                float(rng.integers(45, 49)) * 1000,
                days_ago(rng.integers(1, 25)),
            )
        )

    # 模式3：环形回路
    ring_accounts = [f"C{i}" for i in range(5)]
    for account in ring_accounts:
        add_account(account, "suspicious", "环形回路")
    for idx, account in enumerate(ring_accounts):
        nxt = ring_accounts[(idx + 1) % len(ring_accounts)]
        edges.append(
            (
                account,
                nxt,
                float(rng.integers(80, 160)) * 1000,
                days_ago(rng.integers(1, 20)),
            )
        )

    # 模式4：中转节点（过桥）
    bridge = "B_PASS"
    add_account(bridge, "suspicious", "中转节点")
    for src in rng.choice(normal_accounts, size=4, replace=False):
        edges.append(
            (
                src,
                bridge,
                float(rng.integers(60, 120)) * 1000,
                days_ago(rng.integers(1, 15)),
            )
        )
    for i in range(4):
        target = f"B_OUT{i}"
        add_account(target, "suspicious", "中转节点")
        edges.append(
            (
                bridge,
                target,
                float(rng.integers(55, 115)) * 1000,
                days_ago(rng.integers(1, 15)),
            )
        )

    # 模式5：紧密团伙（社区）
    gang_accounts = [f"G{i}" for i in range(6)]
    for account in gang_accounts:
        add_account(account, "suspicious", "紧密团伙")
    for _ in range(20):
        src, dst = rng.choice(gang_accounts, size=2, replace=False)
        edges.append(
            (
                src,
                dst,
                float(rng.integers(30, 90)) * 1000,
                days_ago(rng.integers(1, 30)),
            )
        )
    edges.append((rng.choice(normal_accounts), rng.choice(gang_accounts), 20000.0, days_ago(60)))

    acc_df = pd.DataFrame(
        [
            {"账户": account, "类型": meta["role"], "植入模式": meta["pattern"]}
            for account, meta in accounts.items()
        ]
    )
    tx_df = pd.DataFrame(edges, columns=["转出账户", "转入账户", "金额", "日期"])
    return acc_df, tx_df


def build_graph(acc_df: pd.DataFrame, tx_df: pd.DataFrame) -> tuple[nx.DiGraph, pd.DataFrame]:
    """构建带金额、最近交易时间和交易次数的有向图。"""
    graph = nx.DiGraph()
    for _, row in acc_df.iterrows():
        graph.add_node(row["账户"], 类型=row["类型"], 植入模式=row["植入模式"])

    tx_df = tx_df.copy()
    tx_df["日期"] = pd.to_datetime(tx_df["日期"])

    for _, row in tx_df.iterrows():
        src, dst = row["转出账户"], row["转入账户"]
        amount, date = row["金额"], row["日期"]
        if graph.has_edge(src, dst):
            graph[src][dst]["weight"] += amount
            graph[src][dst]["last_date"] = max(graph[src][dst]["last_date"], date)
            graph[src][dst]["count"] += 1
        else:
            graph.add_edge(src, dst, weight=amount, last_date=date, count=1)

    return graph, tx_df


def detect_patterns(graph: nx.DiGraph) -> tuple[dict[str, list[str]], dict[str, float]]:
    """检测五种典型洗钱结构，并返回命中标签与结构分。"""
    flags = {node: [] for node in graph.nodes()}
    pattern_score = {node: 0.0 for node in graph.nodes()}

    def add_flag(node: str, label: str) -> None:
        if label not in flags[node]:
            flags[node].append(label)
            pattern_score[node] += 1.0

    in_amount = {
        node: sum(data["weight"] for _, _, data in graph.in_edges(node, data=True))
        for node in graph.nodes()
    }
    out_amount = {
        node: sum(data["weight"] for _, _, data in graph.out_edges(node, data=True))
        for node in graph.nodes()
    }

    for node in graph.nodes():
        in_degree = graph.in_degree(node)
        out_degree = graph.out_degree(node)
        if in_degree >= 3 and in_degree >= out_degree * 2 and in_amount[node] > out_amount[node] * 1.5:
            add_flag(node, "资金漏斗(归集)")

    for node in graph.nodes():
        in_degree = graph.in_degree(node)
        out_degree = graph.out_degree(node)
        if out_degree >= 5 and out_degree >= in_degree * 2 and out_amount[node] > in_amount[node] * 1.5:
            add_flag(node, "资金扇出(拆分)")

    try:
        for cycle in nx.simple_cycles(graph, length_bound=6):
            if len(cycle) < 2:
                continue
            amounts = []
            valid_cycle = True
            for idx, node in enumerate(cycle):
                nxt = cycle[(idx + 1) % len(cycle)]
                if graph.has_edge(node, nxt):
                    amounts.append(graph[node][nxt]["weight"])
                else:
                    valid_cycle = False
                    break
            if valid_cycle and np.mean(amounts) >= 50000:
                for node in cycle:
                    add_flag(node, "环形回路")
    except Exception:
        pass

    positive_in_amounts = [in_amount[node] for node in graph.nodes() if in_amount[node] > 0]
    amount_threshold = np.quantile(positive_in_amounts, 0.6) if positive_in_amounts else 0.0
    for node in graph.nodes():
        in_degree = graph.in_degree(node)
        out_degree = graph.out_degree(node)
        if in_degree >= 2 and out_degree >= 2 and in_amount[node] >= amount_threshold:
            if in_amount[node] > 0 and 0.7 <= out_amount[node] / in_amount[node] <= 1.4:
                add_flag(node, "中转节点(过桥)")

    undirected = graph.to_undirected()
    try:
        communities = nx.community.greedy_modularity_communities(undirected, weight="weight")
        for community in communities:
            members = list(community)
            if 4 <= len(members) <= 12:
                subgraph = undirected.subgraph(members)
                internal_edges = subgraph.number_of_edges()
                external_edges = sum(undirected.degree(node) for node in members) - 2 * internal_edges
                density = nx.density(subgraph)
                avg_internal_degree = 2 * internal_edges / len(members)
                if density > 0.35 and avg_internal_degree > 2.0 and internal_edges > external_edges:
                    for node in members:
                        add_flag(node, "紧密团伙(社区)")
    except Exception:
        pass

    return flags, pattern_score


def trust_propagation_score(
    graph: nx.DiGraph,
    tx_df: pd.DataFrame,
    pattern_score: dict[str, float],
    alpha: float = 0.6,
    iterations: int = 15,
    half_life_days: int = 60,
) -> dict[str, float]:
    """
    自研信任传播风险评分。

    融合三类思想：
    1. GNN 邻居聚合：风险从邻居迭代传来
    2. 区块链信任传播：风险沿资金链条扩散
    3. 区块新鲜度/可信节点：近期边更重要，锚点抑制误报
    """
    del tx_df  # 交易明细已在图边上聚合，保留参数仅为接口语义清晰。

    nodes = list(graph.nodes())
    node_index = {node: idx for idx, node in enumerate(nodes)}
    node_count = len(nodes)

    seed_risk = np.array([pattern_score[node] for node in nodes], dtype=float)
    if seed_risk.max() > 0:
        seed_risk = seed_risk / seed_risk.max()
    risk = seed_risk.copy()

    propagation_matrix = np.zeros((node_count, node_count))
    for src, dst, data in graph.edges(data=True):
        days = (TODAY - data["last_date"].to_pydatetime()).days
        freshness = 0.5 ** (days / half_life_days)
        weighted_value = data["weight"] * freshness
        propagation_matrix[node_index[dst], node_index[src]] += weighted_value

    column_sum = propagation_matrix.sum(axis=0, keepdims=True)
    column_sum[column_sum == 0] = 1.0
    propagation_matrix = propagation_matrix / column_sum

    anchors = [
        node
        for node in nodes
        if graph.nodes[node].get("类型") == "normal" and graph.degree(node) >= 3
    ][:5]
    anchor_mask = np.array([1.0 if node in anchors else 0.0 for node in nodes])

    for _ in range(iterations):
        propagated = propagation_matrix @ risk
        risk = (1 - alpha) * seed_risk + alpha * propagated
        risk = np.maximum(risk, seed_risk * 0.7)
        risk = risk * (1 - 0.3 * anchor_mask)
        if risk.max() > 0:
            risk = risk / risk.max()

    return {node: float(risk[node_index[node]]) for node in nodes}


def explain(
    graph: nx.DiGraph,
    node: str,
    flags: dict[str, list[str]],
    risk: dict[str, float],
) -> str:
    """输出账户高风险的可解释原因。"""
    reasons = []
    if flags[node]:
        reasons.append("命中结构: " + "、".join(flags[node]))

    neighbors = set(graph.predecessors(node)) | set(graph.successors(node))
    high_risk_neighbors = [neighbor for neighbor in neighbors if risk.get(neighbor, 0.0) > 0.4 and neighbor != node]
    if high_risk_neighbors:
        reasons.append(f"与{len(high_risk_neighbors)}个高风险账户存在资金往来")

    if not reasons:
        reasons.append("风险经资金网络传播累积")
    return "；".join(reasons)


def build_account_feature_table(
    graph: nx.DiGraph,
    acc_df: pd.DataFrame,
    flags: dict[str, list[str]],
    risk: dict[str, float],
) -> pd.DataFrame:
    """汇总账户级特征，用于结果导出和可视化。"""
    rows = []
    for node in graph.nodes():
        in_edges = list(graph.in_edges(node, data=True))
        out_edges = list(graph.out_edges(node, data=True))
        in_amount = sum(data["weight"] for _, _, data in in_edges)
        out_amount = sum(data["weight"] for _, _, data in out_edges)
        total_amount = in_amount + out_amount
        neighbors = set(graph.predecessors(node)) | set(graph.successors(node))
        high_risk_neighbors = sum(1 for neighbor in neighbors if risk.get(neighbor, 0.0) > 0.4)
        rows.append(
            {
                "账户": node,
                "入度": graph.in_degree(node),
                "出度": graph.out_degree(node),
                "流入金额": in_amount,
                "流出金额": out_amount,
                "总交易金额": total_amount,
                "命中结构数": len(flags[node]),
                "高风险邻居数": high_risk_neighbors,
                "风险评分": risk[node],
            }
        )

    feature_df = pd.DataFrame(rows)
    feature_df = acc_df.merge(feature_df, on="账户", how="left")
    feature_df["命中模式"] = feature_df["账户"].map(lambda node: "、".join(flags[node]) if flags[node] else "-")
    feature_df["预警解释"] = feature_df["账户"].map(lambda node: explain(graph, node, flags, risk))
    return feature_df


def get_key_accounts() -> dict[str, list[str]]:
    """返回五种结构的核心账户定义，用于评估和可视化。"""
    return {
        "资金漏斗": ["F_HUB"],
        "资金扇出": ["D_SRC"],
        "环形回路": [f"C{i}" for i in range(5)],
        "中转节点": ["B_PASS"],
        "紧密团伙": [f"G{i}" for i in range(6)],
    }


def _apply_clean_axis_style(ax: plt.Axes) -> None:
    """统一子图风格，适合报告和汇报展示。"""
    ax.set_facecolor("white")
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#d1d5db")
    ax.spines["bottom"].set_color("#d1d5db")
    ax.tick_params(colors="#374151")


def _layout_disconnected_subgraph(graph: nx.DiGraph) -> dict[str, np.ndarray]:
    """为含多个连通分量的子图生成更紧凑的布局。"""
    undirected = graph.to_undirected()
    components = [list(component) for component in nx.connected_components(undirected)]
    components.sort(key=len, reverse=True)

    if not components:
        return {}

    component_centers = [
        (0.0, 0.0),
        (2.2, 0.1),
        (-2.2, 0.1),
        (0.0, 1.8),
        (0.0, -1.8),
        (2.0, 1.7),
        (-2.0, 1.7),
        (2.0, -1.7),
        (-2.0, -1.7),
    ]

    pos: dict[str, np.ndarray] = {}
    for idx, component in enumerate(components):
        subgraph = graph.subgraph(component)
        if len(component) == 1:
            local_pos = {component[0]: np.array([0.0, 0.0])}
        else:
            local_pos = nx.spring_layout(
                subgraph,
                seed=RANDOM_SEED + idx,
                k=1.1 / np.sqrt(len(component)),
                iterations=250,
            )

        local_array = np.array([local_pos[node] for node in component], dtype=float)
        local_array -= local_array.mean(axis=0)
        max_abs = max(np.abs(local_array).max(), 1e-6)
        local_array = local_array / max_abs

        if idx < len(component_centers):
            center = np.array(component_centers[idx], dtype=float)
        else:
            row = idx // 3
            col = idx % 3
            center = np.array([(col - 1) * 2.2, -(row + 1) * 1.8], dtype=float)

        scale = 0.85 + 0.08 * np.sqrt(max(len(component), 1))
        for node_idx, node in enumerate(component):
            pos[node] = local_array[node_idx] * scale + center

    return pos


def _top_context_neighbors(
    graph: nx.DiGraph,
    feature_df: pd.DataFrame,
    suspicious_nodes: list[str],
    limit: int,
) -> list[str]:
    """为每类结构挑选少量正常上下文账户，便于展示资金来源/去向。"""
    feature_index = feature_df.set_index("账户")
    candidates: dict[str, float] = {}

    for node in suspicious_nodes:
        for src, _, data in graph.in_edges(node, data=True):
            if feature_index.loc[src, "类型"] == "normal":
                candidates[src] = max(candidates.get(src, 0.0), float(data["weight"]))
        for _, dst, data in graph.out_edges(node, data=True):
            if feature_index.loc[dst, "类型"] == "normal":
                candidates[dst] = max(candidates.get(dst, 0.0), float(data["weight"]))

    ranked = sorted(candidates.items(), key=lambda item: item[1], reverse=True)
    return [node for node, _ in ranked[:limit]]


def _build_structure_showcase(
    graph: nx.DiGraph,
    feature_df: pd.DataFrame,
) -> tuple[nx.DiGraph, dict[str, np.ndarray], dict[str, str]]:
    """构造覆盖全部五种结构的展示子图和手工布局。"""
    feature_index = feature_df.set_index("账户")
    selected_nodes: set[str] = set()
    cluster_map: dict[str, str] = {}

    pattern_nodes = {
        pattern: feature_index[
            (feature_index["植入模式"] == pattern) & (feature_index["类型"] == "suspicious")
        ].sort_values("风险评分", ascending=False).index.tolist()
        for pattern in PATTERN_ORDER
    }
    context_limits = {"资金漏斗": 4, "资金扇出": 0, "环形回路": 0, "中转节点": 4, "紧密团伙": 1}

    for pattern, nodes in pattern_nodes.items():
        for node in nodes:
            selected_nodes.add(node)
            cluster_map[node] = pattern
        for node in _top_context_neighbors(graph, feature_df, nodes, context_limits[pattern]):
            selected_nodes.add(node)
            cluster_map[node] = pattern

    subgraph = graph.subgraph(selected_nodes).copy()
    pos: dict[str, np.ndarray] = {}

    # 资金漏斗：左侧来源 -> 中间收集 -> 右侧枢纽
    funnel_nodes = pattern_nodes["资金漏斗"]
    funnel_hub = next(node for node in funnel_nodes if "HUB" in node)
    funnel_collectors = sorted([node for node in funnel_nodes if "COL" in node])
    funnel_context = sorted([node for node, pat in cluster_map.items() if pat == "资金漏斗" and node not in funnel_nodes])
    funnel_center = np.array(PATTERN_STYLE["资金漏斗"]["center"], dtype=float)
    pos[funnel_hub] = funnel_center + np.array([1.1, 0.0])
    collector_offsets = [np.array([0.0, 0.9]), np.array([0.0, 0.0]), np.array([0.0, -0.9])]
    for node, offset in zip(funnel_collectors, collector_offsets):
        pos[node] = funnel_center + offset
    for idx, node in enumerate(funnel_context):
        ypos = np.linspace(1.2, -1.2, num=max(len(funnel_context), 1))[idx]
        pos[node] = funnel_center + np.array([-1.2, ypos])

    # 资金扇出：中心源头 -> 扇形多目标
    fanout_nodes = sorted(pattern_nodes["资金扇出"])
    fanout_source = next(node for node in fanout_nodes if "SRC" in node)
    fanout_targets = [node for node in fanout_nodes if node != fanout_source]
    fanout_center = np.array(PATTERN_STYLE["资金扇出"]["center"], dtype=float)
    pos[fanout_source] = fanout_center
    angles = np.linspace(-0.95, 0.95, num=len(fanout_targets))
    for node, angle in zip(fanout_targets, angles):
        pos[node] = fanout_center + np.array([1.25 * np.cos(angle), 1.0 * np.sin(angle)])

    # 环形回路：完整标出所有成环节点
    ring_nodes = sorted(pattern_nodes["环形回路"])
    ring_center = np.array(PATTERN_STYLE["环形回路"]["center"], dtype=float)
    ring_angles = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, num=len(ring_nodes), endpoint=False)
    for node, angle in zip(ring_nodes, ring_angles):
        pos[node] = ring_center + np.array([1.15 * np.cos(angle), 1.0 * np.sin(angle)])

    # 中转节点：左侧转入 -> 中间过桥 -> 右侧转出
    bridge_nodes = pattern_nodes["中转节点"]
    bridge_pass = next(node for node in bridge_nodes if "PASS" in node)
    bridge_outs = sorted([node for node in bridge_nodes if node != bridge_pass])
    bridge_context = sorted([node for node, pat in cluster_map.items() if pat == "中转节点" and node not in bridge_nodes])
    bridge_center = np.array(PATTERN_STYLE["中转节点"]["center"], dtype=float)
    pos[bridge_pass] = bridge_center
    for idx, node in enumerate(bridge_context):
        ypos = np.linspace(1.0, -1.0, num=max(len(bridge_context), 1))[idx]
        pos[node] = bridge_center + np.array([-1.25, ypos])
    for idx, node in enumerate(bridge_outs):
        ypos = np.linspace(1.0, -1.0, num=max(len(bridge_outs), 1))[idx]
        pos[node] = bridge_center + np.array([1.25, ypos])

    # 紧密团伙：内部紧密成团 + 少量外部连接
    gang_nodes = sorted(pattern_nodes["紧密团伙"])
    gang_context = sorted([node for node, pat in cluster_map.items() if pat == "紧密团伙" and node not in gang_nodes])
    gang_center = np.array(PATTERN_STYLE["紧密团伙"]["center"], dtype=float)
    gang_angles = np.linspace(0, 2 * np.pi, num=len(gang_nodes), endpoint=False)
    for idx, node in enumerate(gang_nodes):
        radius = 0.78 + 0.08 * (idx % 2)
        pos[node] = gang_center + np.array([radius * np.cos(gang_angles[idx]), radius * np.sin(gang_angles[idx])])
    for idx, node in enumerate(gang_context):
        pos[node] = gang_center + np.array([0.0, -1.35 - idx * 0.3])

    return subgraph, pos, cluster_map


def _draw_structure_legend(ax: plt.Axes) -> None:
    """绘制结构类型图例。"""
    handles = [
        Line2D(
            [0],
            [0],
            marker=PATTERN_STYLE[pattern]["shape"],
            linestyle="",
            markersize=9,
            markerfacecolor=PATTERN_STYLE[pattern]["color"],
            markeredgecolor="white",
            label=pattern,
        )
        for pattern in PATTERN_ORDER
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=8,
            markerfacecolor=PATTERN_STYLE["正常上下文"]["color"],
            markeredgecolor="white",
            label="正常上下文",
        )
    )
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=6,
        frameon=False,
        fontsize=9,
    )


def _annotate_structure_labels(
    ax: plt.Axes,
    nodes: list[str],
    pos: dict[str, np.ndarray],
    feature_index: pd.DataFrame,
    cluster_map: dict[str, str],
    show_score: bool,
) -> None:
    """给可疑账户添加外置标签，避免与节点本体重叠。"""
    pattern_groups: dict[str, list[str]] = {pattern: [] for pattern in PATTERN_ORDER}
    for node in nodes:
        pattern_groups[cluster_map[node]].append(node)

    for pattern in PATTERN_ORDER:
        cluster_nodes = sorted(pattern_groups[pattern])
        center = np.array(PATTERN_STYLE[pattern]["center"], dtype=float)
        for idx, node in enumerate(cluster_nodes):
            node_pos = np.array(pos[node], dtype=float)
            vec = node_pos - center
            norm = np.linalg.norm(vec)
            if norm < 1e-6:
                angle = -0.7 + idx * 0.35
                vec = np.array([np.cos(angle), np.sin(angle)])
            else:
                vec = vec / norm
            tangential = np.array([-vec[1], vec[0]]) * (0.12 if idx % 2 == 0 else -0.12)
            label_pos = node_pos + vec * 0.42 + tangential
            ax.plot(
                [node_pos[0], label_pos[0]],
                [node_pos[1], label_pos[1]],
                color="#94a3b8",
                linewidth=0.8,
                alpha=0.9,
                zorder=4,
            )
            if show_score:
                label_text = f"{node}\n{feature_index.loc[node, '风险评分']:.2f}"
            else:
                label_text = node
            ax.text(
                label_pos[0],
                label_pos[1],
                label_text,
                fontsize=8.3,
                fontweight="bold",
                ha="center",
                va="center",
                color="#111827",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#d1d5db", alpha=0.96),
                zorder=5,
            )


def visualize_network(graph: nx.DiGraph, feature_df: pd.DataFrame) -> str:
    """展示五种洗钱结构的总览网络图，确保五类结构全部出现。"""
    subgraph, pos, cluster_map = _build_structure_showcase(graph, feature_df)
    feature_index = feature_df.set_index("账户")
    suspicious_nodes = [node for node in subgraph.nodes() if feature_index.loc[node, "类型"] == "suspicious"]
    context_nodes = [node for node in subgraph.nodes() if node not in suspicious_nodes]

    fig, ax = plt.subplots(figsize=(15, 9.2), facecolor="white")

    edge_colors = [PATTERN_STYLE[cluster_map[src]]["color"] for src, _, _ in subgraph.edges(data=True)]
    edge_weights = np.array([data["weight"] for _, _, data in subgraph.edges(data=True)], dtype=float)
    max_weight = max(edge_weights.max(), 1.0) if len(edge_weights) else 1.0
    edge_widths = [1.1 + 2.6 * np.sqrt(data["weight"] / max_weight) for _, _, data in subgraph.edges(data=True)]
    nx.draw_networkx_edges(
        subgraph,
        pos,
        width=edge_widths,
        edge_color=edge_colors,
        alpha=0.26,
        arrows=True,
        arrowsize=11,
        arrowstyle="-|>",
        connectionstyle="arc3,rad=0.08",
        min_source_margin=10,
        min_target_margin=10,
        ax=ax,
    )

    for pattern in PATTERN_ORDER:
        pattern_nodes = [
            node
            for node in suspicious_nodes
            if feature_index.loc[node, "植入模式"] == pattern
        ]
        if not pattern_nodes:
            continue
        sizes = [
            520 + feature_index.loc[node, "风险评分"] * 1150 + feature_index.loc[node, "命中结构数"] * 80
            for node in pattern_nodes
        ]
        nx.draw_networkx_nodes(
            subgraph,
            pos,
            nodelist=pattern_nodes,
            node_shape=PATTERN_STYLE[pattern]["shape"],
            node_color=PATTERN_STYLE[pattern]["color"],
            node_size=sizes,
            alpha=0.93,
            edgecolors="#ffffff",
            linewidths=1.3,
            ax=ax,
        )

    if context_nodes:
        nx.draw_networkx_nodes(
            subgraph,
            pos,
            nodelist=context_nodes,
            node_shape="o",
            node_color=PATTERN_STYLE["正常上下文"]["color"],
            node_size=[300 + feature_index.loc[node, "风险评分"] * 500 for node in context_nodes],
            alpha=0.85,
            edgecolors="#ffffff",
            linewidths=1.0,
            ax=ax,
        )

    _annotate_structure_labels(ax, suspicious_nodes, pos, feature_index, cluster_map, show_score=False)
    _draw_structure_legend(ax)

    fig.suptitle("五种洗钱结构网络总览", fontsize=20, fontweight="bold", x=0.06, ha="left", y=0.965)
    ax.axis("off")
    plt.tight_layout(rect=[0, 0.04, 1, 0.92])

    output_path = os.path.join(OUTPUT_DIR, "资金网络风险图.png")
    plt.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()
    return output_path


def visualize_network_focus(graph: nx.DiGraph, feature_df: pd.DataFrame) -> str:
    """展示五类结构核心账户的风险传播图，标签外置避免遮挡。"""
    subgraph, pos, cluster_map = _build_structure_showcase(graph, feature_df)
    feature_index = feature_df.set_index("账户")
    suspicious_nodes = [node for node in subgraph.nodes() if feature_index.loc[node, "类型"] == "suspicious"]
    context_nodes = [node for node in subgraph.nodes() if node not in suspicious_nodes]

    fig, ax = plt.subplots(figsize=(15, 9.2), facecolor="white")

    edge_weights = np.array([data["weight"] for _, _, data in subgraph.edges(data=True)], dtype=float)
    max_weight = max(edge_weights.max(), 1.0) if len(edge_weights) else 1.0
    edge_widths = [1.0 + 2.8 * np.sqrt(data["weight"] / max_weight) for _, _, data in subgraph.edges(data=True)]
    nx.draw_networkx_edges(
        subgraph,
        pos,
        width=edge_widths,
        edge_color="#cbd5e1",
        alpha=0.55,
        arrows=True,
        arrowsize=11,
        arrowstyle="-|>",
        connectionstyle="arc3,rad=0.08",
        min_source_margin=10,
        min_target_margin=10,
        ax=ax,
    )

    for pattern in PATTERN_ORDER:
        pattern_nodes = [
            node
            for node in suspicious_nodes
            if feature_index.loc[node, "植入模式"] == pattern
        ]
        if not pattern_nodes:
            continue
        sizes = [560 + feature_index.loc[node, "风险评分"] * 1450 for node in pattern_nodes]
        nx.draw_networkx_nodes(
            subgraph,
            pos,
            nodelist=pattern_nodes,
            node_shape=PATTERN_STYLE[pattern]["shape"],
            node_color=[feature_index.loc[node, "风险评分"] for node in pattern_nodes],
            node_size=sizes,
            cmap="YlOrRd",
            vmin=0,
            vmax=1,
            edgecolors=PATTERN_STYLE[pattern]["color"],
            linewidths=2.0,
            ax=ax,
        )

    if context_nodes:
        nx.draw_networkx_nodes(
            subgraph,
            pos,
            nodelist=context_nodes,
            node_shape="o",
            node_color=[feature_index.loc[node, "风险评分"] for node in context_nodes],
            node_size=[280 + feature_index.loc[node, "风险评分"] * 480 for node in context_nodes],
            cmap="YlOrRd",
            vmin=0,
            vmax=1,
            edgecolors="#ffffff",
            linewidths=1.0,
            alpha=0.90,
            ax=ax,
        )

    # 单独创建颜色条，避免依赖最后一次 draw 调用的返回对象。
    cmap = matplotlib.colormaps["YlOrRd"]
    norm = matplotlib.colors.Normalize(vmin=0, vmax=1)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    colorbar = fig.colorbar(sm, ax=ax, shrink=0.80, pad=0.02)
    colorbar.set_label("风险评分", fontsize=10)
    colorbar.outline.set_edgecolor("#9ca3af")

    _annotate_structure_labels(ax, suspicious_nodes, pos, feature_index, cluster_map, show_score=True)
    _draw_structure_legend(ax)

    fig.suptitle("核心账户风险传播图", fontsize=20, fontweight="bold", x=0.06, ha="left", y=0.965)
    ax.axis("off")
    plt.tight_layout(rect=[0, 0.04, 1, 0.92])

    output_path = os.path.join(OUTPUT_DIR, "资金网络风险图_优化版.png")
    plt.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()
    return output_path


def visualize_top_accounts(feature_df: pd.DataFrame) -> str:
    """绘制更适合展示的 Top 风险账户图。"""
    top = feature_df.sort_values("风险评分", ascending=False).head(12).copy()
    top = top.iloc[::-1]

    fig, ax = plt.subplots(figsize=(11.5, 7.2), facecolor="white")
    _apply_clean_axis_style(ax)

    colors = ["#c2410c" if kind == "suspicious" else "#3b82f6" for kind in top["类型"]]
    ax.hlines(y=top["账户"], xmin=0, xmax=top["风险评分"], color="#cbd5e1", linewidth=3, alpha=0.85)
    ax.scatter(
        top["风险评分"],
        top["账户"],
        s=170 + top["命中结构数"] * 55,
        c=colors,
        edgecolors="white",
        linewidths=1.2,
        zorder=3,
    )

    for _, row in top.iterrows():
        ax.text(
            row["风险评分"] + 0.015,
            row["账户"],
            f"{row['风险评分']:.2f} | {row['植入模式']}",
            va="center",
            fontsize=9,
            color="#374151",
        )

    ax.set_xlim(0, min(1.08, max(top["风险评分"]) + 0.16))
    ax.set_xlabel("风险评分", fontsize=11)
    ax.set_ylabel("")
    fig.suptitle("Top 风险账户", fontsize=19, fontweight="bold", x=0.06, ha="left", y=0.965)
    plt.tight_layout(rect=[0, 0, 1, 0.91])

    output_path = os.path.join(OUTPUT_DIR, "Top风险账户.png")
    plt.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()
    return output_path


def visualize_risk_distribution(feature_df: pd.DataFrame) -> str:
    """展示正常账户与可疑账户的风险分布差异。"""
    fig, ax = plt.subplots(figsize=(9, 6), facecolor="white")
    _apply_clean_axis_style(ax)

    suspicious = feature_df[feature_df["类型"] == "suspicious"]["风险评分"].values
    normal = feature_df[feature_df["类型"] == "normal"]["风险评分"].values
    box = ax.boxplot(
        [normal, suspicious],
        vert=True,
        patch_artist=True,
        tick_labels=["正常账户", "可疑账户"],
        widths=0.5,
        medianprops={"color": "#111827", "linewidth": 1.5},
    )
    for patch, color in zip(box["boxes"], ["#93c5fd", "#fdba74"]):
        patch.set_facecolor(color)
        patch.set_edgecolor("#9ca3af")
        patch.set_alpha(0.9)

    for xpos, series, color in [(1, normal, "#2563eb"), (2, suspicious, "#ea580c")]:
        jitter = rng.uniform(-0.09, 0.09, size=len(series))
        ax.scatter(
            np.full(len(series), xpos) + jitter,
            series,
            s=35,
            color=color,
            alpha=0.65,
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
        )

    ax.set_ylabel("风险评分")
    fig.suptitle("风险分布对比", fontsize=18, fontweight="bold", x=0.07, ha="left", y=0.965)
    plt.tight_layout(rect=[0, 0, 1, 0.91])

    output_path = os.path.join(OUTPUT_DIR, "风险分布对比.png")
    plt.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()
    return output_path


def visualize_pattern_summary(feature_df: pd.DataFrame) -> str:
    """展示核心账户命中率与各结构平均风险，避免统计口径歧义。"""
    pattern_labels = PATTERN_ORDER
    key_accounts = get_key_accounts()
    hit_rates = []
    avg_risks = []

    for pattern in pattern_labels:
        keys = key_accounts[pattern]
        matched = feature_df.set_index("账户").loc[keys, "命中模式"].ne("-")
        hit_rates.append(float(matched.mean()))
        suspicious_in_pattern = feature_df[
            (feature_df["类型"] == "suspicious") & (feature_df["植入模式"] == pattern)
        ]
        avg_risks.append(float(suspicious_in_pattern["风险评分"].mean()) if not suspicious_in_pattern.empty else 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5), facecolor="white")
    for ax in axes:
        _apply_clean_axis_style(ax)

    bar_colors = ["#f59e0b", "#f97316", "#ef4444", "#8b5cf6", "#14b8a6"]
    axes[0].bar(pattern_labels, hit_rates, color=bar_colors, alpha=0.9)
    axes[0].set_title("核心账户命中率", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("命中率")
    axes[0].set_ylim(0, 1.08)
    axes[0].tick_params(axis="x", rotation=20)
    for idx, value in enumerate(hit_rates):
        axes[0].text(idx, value + 0.03, f"{value:.0%}", ha="center", fontsize=9, color="#374151")

    axes[1].bar(pattern_labels, avg_risks, color=bar_colors, alpha=0.9)
    axes[1].set_title("植入结构平均风险", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("平均风险评分")
    axes[1].tick_params(axis="x", rotation=20)
    for idx, value in enumerate(avg_risks):
        axes[1].text(idx, value + 0.01, f"{value:.2f}", ha="center", fontsize=9, color="#374151")

    fig.suptitle("五种洗钱结构检测概览", fontsize=18, fontweight="bold", x=0.06, ha="left", y=0.965)
    plt.tight_layout(rect=[0, 0, 1, 0.91])

    output_path = os.path.join(OUTPUT_DIR, "结构命中统计.png")
    plt.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()
    return output_path


def visualize_feature_scatter(feature_df: pd.DataFrame) -> str:
    """展示账户收支特征与风险评分的关系。"""
    fig, ax = plt.subplots(figsize=(10, 7), facecolor="white")
    _apply_clean_axis_style(ax)

    plot_df = feature_df.copy()
    plot_df["流入金额_log"] = np.log10(plot_df["流入金额"] + 1000)
    plot_df["流出金额_log"] = np.log10(plot_df["流出金额"] + 1000)
    sizes = 60 + np.sqrt(plot_df["总交易金额"] / 1000 + 1) * 18

    scatter = ax.scatter(
        plot_df["流入金额_log"],
        plot_df["流出金额_log"],
        s=sizes,
        c=plot_df["风险评分"],
        cmap="YlOrRd",
        vmin=0,
        vmax=1,
        alpha=0.82,
        edgecolors="#ffffff",
        linewidths=0.8,
    )

    for _, row in plot_df.sort_values("风险评分", ascending=False).head(8).iterrows():
        ax.text(
            row["流入金额_log"] + 0.01,
            row["流出金额_log"] + 0.01,
            row["账户"],
            fontsize=8.5,
            color="#374151",
        )

    colorbar = fig.colorbar(scatter, ax=ax, pad=0.02)
    colorbar.set_label("风险评分", fontsize=10)
    colorbar.outline.set_edgecolor("#9ca3af")

    ax.set_xlabel("log10(流入金额 + 1000)")
    ax.set_ylabel("log10(流出金额 + 1000)")
    fig.suptitle("账户收支特征散点图", fontsize=18, fontweight="bold", x=0.07, ha="left", y=0.965)
    plt.tight_layout(rect=[0, 0, 1, 0.91])

    output_path = os.path.join(OUTPUT_DIR, "账户特征散点图.png")
    plt.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()
    return output_path


def visualize_dashboard(feature_df: pd.DataFrame) -> str:
    """生成一个适合汇报展示的风险总览仪表板。"""
    top = feature_df.sort_values("风险评分", ascending=False).head(8).copy().iloc[::-1]
    suspicious_mean = feature_df.loc[feature_df["类型"] == "suspicious", "风险评分"].mean()
    normal_mean = feature_df.loc[feature_df["类型"] == "normal", "风险评分"].mean()

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), facecolor="white")
    axes = axes.ravel()
    for ax in axes:
        _apply_clean_axis_style(ax)

    axes[0].barh(top["账户"], top["风险评分"], color="#ea580c", alpha=0.9)
    axes[0].set_title("Top8 风险账户", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("风险评分")

    axes[1].bar(["可疑账户", "正常账户"], [suspicious_mean, normal_mean], color=["#f97316", "#60a5fa"], width=0.55)
    axes[1].set_title("平均风险对比", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("平均风险评分")
    for idx, value in enumerate([suspicious_mean, normal_mean]):
        axes[1].text(idx, value + 0.01, f"{value:.3f}", ha="center", fontsize=10, color="#374151")

    pattern_counts = feature_df["命中结构数"].value_counts().sort_index()
    axes[2].bar(pattern_counts.index.astype(str), pattern_counts.values, color="#8b5cf6", alpha=0.9)
    axes[2].set_title("命中结构数分布", fontsize=13, fontweight="bold")
    axes[2].set_xlabel("单账户命中结构数")
    axes[2].set_ylabel("账户数")

    axes[3].scatter(
        feature_df["命中结构数"],
        feature_df["高风险邻居数"],
        s=70 + feature_df["风险评分"] * 260,
        c=feature_df["风险评分"],
        cmap="YlOrRd",
        vmin=0,
        vmax=1,
        alpha=0.82,
        edgecolors="white",
        linewidths=0.7,
    )
    axes[3].set_title("结构命中 vs 高风险邻居", fontsize=13, fontweight="bold")
    axes[3].set_xlabel("命中结构数")
    axes[3].set_ylabel("高风险邻居数")

    fig.suptitle("反洗钱风险总览仪表板", fontsize=20, fontweight="bold", x=0.06, ha="left", y=0.965)
    plt.tight_layout(rect=[0, 0, 1, 0.91])

    output_path = os.path.join(OUTPUT_DIR, "风险总览仪表板.png")
    plt.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()
    return output_path


def main() -> None:
    """执行完整 v2 Demo 流程。"""
    print("=" * 60)
    print("  反洗钱可疑账户识别 · 完整 Demo（5种结构 + 信任传播评分）")
    print("  （数据全部随机模拟，不涉及真实客户信息）")
    print("=" * 60)

    acc_df, tx_df = generate_mock_data()
    print(f"\n[1] 模拟数据：{len(acc_df)} 个账户，{len(tx_df)} 笔交易")
    tx_output = os.path.join(OUTPUT_DIR, "模拟交易数据.csv")
    tx_df.to_csv(tx_output, index=False, encoding="utf-8-sig")

    graph, tx_df = build_graph(acc_df, tx_df)
    print(f"[2] 资金关系图：{graph.number_of_nodes()} 个节点，{graph.number_of_edges()} 条边")

    flags, pattern_score = detect_patterns(graph)
    print("[3] 五种洗钱结构检测完成")

    risk = trust_propagation_score(graph, tx_df, pattern_score)
    print("[4] 信任传播风险评分完成")

    result = build_account_feature_table(graph, acc_df, flags, risk)
    result["风险评分"] = result["风险评分"].round(3)
    result = result.sort_values("风险评分", ascending=False)

    score_output = os.path.join(OUTPUT_DIR, "账户风险评分结果.csv")
    result.to_csv(score_output, index=False, encoding="utf-8-sig")

    print("\n[5] 风险评分 Top12：")
    print("-" * 60)
    print(result[["账户", "类型", "植入模式", "命中模式", "风险评分"]].head(12).to_string(index=False))

    print("\n[6] 五种洗钱结构检出情况（核心账户）：")
    key_accounts = get_key_accounts()
    for pattern, accounts in key_accounts.items():
        detected = sum(1 for account in accounts if flags[account])
        status = "OK" if detected == len(accounts) else ("PARTIAL" if detected > 0 else "MISS")
        avg_risk = np.mean([risk[account] for account in accounts])
        print(f"  {status} {pattern}: 核心账户 {detected}/{len(accounts)} 命中，平均风险 {avg_risk:.2f}")

    suspicious_accounts = acc_df[acc_df["类型"] == "suspicious"]["账户"].tolist()
    normal_accounts = acc_df[acc_df["类型"] == "normal"]["账户"].tolist()
    print(f"\n  可疑账户平均风险: {np.mean([risk[account] for account in suspicious_accounts]):.3f}")
    print(f"  正常账户平均风险: {np.mean([risk[account] for account in normal_accounts]):.3f}")

    print("\n[7] 可解释样例（Top5 高风险账户）：")
    for account in result.head(5)["账户"]:
        print(f"  {account}（风险 {risk[account]:.2f}）：{explain(graph, account, flags, risk)}")

    print("\n[8] 生成可视化...")
    network_plot = visualize_network(graph, result)
    network_focus_plot = visualize_network_focus(graph, result)
    top_plot = visualize_top_accounts(result)
    distribution_plot = visualize_risk_distribution(result)
    pattern_plot = visualize_pattern_summary(result)
    scatter_plot = visualize_feature_scatter(result)
    dashboard_plot = visualize_dashboard(result)
    print(f"  资金网络风险图: {network_plot}")
    print(f"  高风险关联子图: {network_focus_plot}")
    print(f"  Top 风险账户图: {top_plot}")
    print(f"  风险分布对比图: {distribution_plot}")
    print(f"  结构命中统计图: {pattern_plot}")
    print(f"  账户特征散点图: {scatter_plot}")
    print(f"  风险总览仪表板: {dashboard_plot}")

    print("\n" + "=" * 60)
    print("  Demo 运行完成！结果已保存到 outputs/ 文件夹")
    print("=" * 60)


if __name__ == "__main__":
    main()

