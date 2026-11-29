"""LangGraph 5-Node AML Investigation & HITL Compliance Review Agent."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

AML_REGULATIONS = {
    "资金漏斗": "《金融机构大额交易和可疑交易报告管理办法》第十一条：多账户分散转入、短期集中归集且与客户身份背景明显不符。",
    "资金扇出": "《证券公司反洗钱工作指引》：资金化整为零拆分转出，存在规避大额交易监测阈值特征。",
    "环形回路": "《证券期货业反洗钱工作实施办法》：关联账户间资金闭环空转、制造虚假交易流水。",
    "中转节点": "《金融机构大额交易和可疑交易报告管理办法》：账户快进快出、资金停留时间极短且流入流出高度平衡（需人工排除正常过桥业务）。",
    "紧密团伙": "《证券公司反洗钱工作指引》：多账户高频内部互转形成高密度可疑交易社区，需重点排查实际控制人关联。",
}


class AMLInvestigationState(TypedDict, total=False):
    account_id: str
    account_info: dict[str, Any]
    ego_edges: list[dict[str, Any]]
    matched_clauses: list[dict[str, str]]
    trace: list[str]
    decision: str | None  # "confirm_sar" | "dismiss_fp"
    analyst_note: str
    sar_draft: dict[str, Any]


def graph_screen(state: AMLInvestigationState) -> dict[str, Any]:
    return {"trace": [*state.get("trace", []), "graph_screen"]}


def pattern_evidence(state: AMLInvestigationState) -> dict[str, Any]:
    return {"trace": [*state.get("trace", []), "pattern_evidence"]}


def compliance_rag_match(state: AMLInvestigationState) -> dict[str, Any]:
    info = state["account_info"]
    hits = info.get("hits", [])
    clauses = [
        {"pattern": p, "clause": AML_REGULATIONS[p]}
        for p in hits
        if p in AML_REGULATIONS
    ]
    if not clauses:
        clauses = [{"pattern": "邻接传染风险", "clause": "《证券公司反洗钱工作指引》：虽未直接命中高危结构，但与高风险账户存在大额/高频资金往来，建议结合 KYC 人工复核。"}]
    return {
        "matched_clauses": clauses,
        "trace": [*state.get("trace", []), "compliance_rag_match"],
    }


def hitl_compliance_review(state: AMLInvestigationState) -> dict[str, Any]:
    info = state["account_info"]
    edges = sorted(state.get("ego_edges", []), key=lambda e: e.get("amount", 0), reverse=True)[:4]
    res = interrupt(
        {
            "type": "aml_hitl_review",
            "account_id": state["account_id"],
            "score": info.get("score"),
            "hits": info.get("hits", []),
            "matched_clauses": state.get("matched_clauses", []),
            "ego_edges_count": len(state.get("ego_edges", [])),
            "top_ego_flows": edges,
        }
    )
    decision = res.get("decision", "confirm_sar") if isinstance(res, dict) else "confirm_sar"
    note = res.get("note", "") if isinstance(res, dict) else ""
    return {
        "decision": decision,
        "analyst_note": note,
        "trace": [*state.get("trace", []), "hitl_compliance_review"],
    }


def finalize_sar_case(state: AMLInvestigationState) -> dict[str, Any]:
    info = state["account_info"]
    decision = state.get("decision", "confirm_sar")
    verdict_label = "确认可疑 · 生成 SAR 初稿（待合规部复核上报）" if decision == "confirm_sar" else "人工排除误报 · 标记正常上下文"
    sar = {
        "case_id": f"SAR-MOCK-{state['account_id']}",
        "account_id": state["account_id"],
        "verdict": decision,
        "verdict_label": verdict_label,
        "risk_score": info.get("score"),
        "seed_score": info.get("seed"),
        "patterns": info.get("hits", []),
        "reason": info.get("reason", ""),
        "in_amt": info.get("in_amt", 0),
        "out_amt": info.get("out_amt", 0),
        "matched_clauses": state.get("matched_clauses", []),
        "ego_edges": state.get("ego_edges", [])[:12],
        "analyst_note": state.get("analyst_note", ""),
        "compliance_boundary": "本报告基于 100% 随机模拟数据生成，仅供方法验证与合规人工复核辅助，不构成自动定性。",
    }
    return {
        "sar_draft": sar,
        "trace": [*state.get("trace", []), "finalize_sar_case"],
    }


AML_GRAPH_NODES = [
    {"id": "graph_screen", "label": "1. 图谱子图提取", "desc": "Ego-Subgraph Extraction"},
    {"id": "pattern_evidence", "label": "2. 五类结构取证", "desc": "5-Pattern & Propagation"},
    {"id": "compliance_rag_match", "label": "3. 反洗钱法规匹配", "desc": "AML Clause Retrieval"},
    {"id": "hitl_compliance_review", "label": "4. 合规官审批 (HITL)", "desc": "LangGraph interrupt() Gate"},
    {"id": "finalize_sar_case", "label": "5. 归档 SAR 初稿", "desc": "Auditable Report Export"},
]


def build_aml_graph(checkpointer=None):
    builder = StateGraph(AMLInvestigationState)
    builder.add_node("graph_screen", graph_screen)
    builder.add_node("pattern_evidence", pattern_evidence)
    builder.add_node("compliance_rag_match", compliance_rag_match)
    builder.add_node("hitl_compliance_review", hitl_compliance_review)
    builder.add_node("finalize_sar_case", finalize_sar_case)

    builder.add_edge(START, "graph_screen")
    builder.add_edge("graph_screen", "pattern_evidence")
    builder.add_edge("pattern_evidence", "compliance_rag_match")
    builder.add_edge("compliance_rag_match", "hitl_compliance_review")
    builder.add_edge("hitl_compliance_review", "finalize_sar_case")
    builder.add_edge("finalize_sar_case", END)
    return builder.compile(checkpointer=checkpointer)


def propose_investigation(
    account_id: str,
    account_info: dict[str, Any],
    ego_edges: list[dict[str, Any]],
    thread_id: str,
    db_path: str | Path,
) -> dict[str, Any]:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    try:
        graph = build_aml_graph(checkpointer=SqliteSaver(conn))
        out = graph.invoke(
            {
                "account_id": account_id,
                "account_info": account_info,
                "ego_edges": ego_edges,
                "trace": [],
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        intr = out["__interrupt__"][0]
        return {
            "status": "awaiting_review",
            "thread_id": thread_id,
            "trace": out.get("trace", []),
            "proposal": getattr(intr, "value", intr),
        }
    finally:
        conn.close()


def render_sar_markdown(sar: dict[str, Any]) -> str:
    """Format a structured SAR draft into an analyst-ready Markdown audit report."""
    clauses = "\n".join(
        f"- **{c.get('pattern')}**: {c.get('clause')}" for c in sar.get("matched_clauses", [])
    )
    edges = "\n".join(
        f"- `{e.get('src')} -> {e.get('dst')}`: ¥{e.get('amount', 0):,.1f} ({e.get('count', 1)} 笔, 最近 {e.get('last_date', '')})"
        for e in sar.get("ego_edges", [])[:6]
    )
    return (
        f"# 可疑交易人工复核报告 ({sar.get('case_id')})\n\n"
        f"- **目标账户**: `{sar.get('account_id')}`\n"
        f"- **复核结论**: {sar.get('verdict_label')}\n"
        f"- **风险评分**: `{sar.get('risk_score')}` (种子分 `{sar.get('seed_score')}`)\n"
        f"- **命中结构**: {', '.join(sar.get('patterns', [])) or '邻接传染'}\n"
        f"- **复核备注**: {sar.get('analyst_note') or '无'}\n\n"
        f"## 触发依据\n{sar.get('reason')}\n\n"
        f"## 关键资金流向 (Ego-Subgraph)\n{edges or '- 无'}\n\n"
        f"## 匹配反洗钱法规条文\n{clauses or '- 无'}\n\n"
        f"> **合规边界声明**: {sar.get('compliance_boundary')}\n"
    )


def decide_investigation(
    thread_id: str,
    decision: str,
    note: str,
    db_path: str | Path,
) -> dict[str, Any]:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    try:
        graph = build_aml_graph(checkpointer=SqliteSaver(conn))
        out = graph.invoke(
            Command(resume={"decision": decision, "note": note}),
            config={"configurable": {"thread_id": thread_id}},
        )
        sar = out["sar_draft"]
        return {
            "status": "completed",
            "thread_id": thread_id,
            "trace": out.get("trace", []),
            "sar_draft": sar,
            "sar_markdown": render_sar_markdown(sar),
        }
    finally:
        conn.close()
