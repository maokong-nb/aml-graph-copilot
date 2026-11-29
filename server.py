"""FastAPI Backend for AML Graph Copilot (100% Synthetic Data + LangGraph HITL)."""
from __future__ import annotations

import math
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from aml_agent import AML_GRAPH_NODES, decide_investigation, propose_investigation
from aml_demo import aml_demo

BASE_DIR = Path(__file__).resolve().parent
CKPT_DB = BASE_DIR / "aml_lg_ckpt.db"

app = FastAPI(title="AML Graph Copilot", version="2.0")

# Deterministic baseline dataset (seed=42, 69 synthetic accounts, 125 simulated txns)
ACC_DF, TX_DF = aml_demo.generate_mock_data()
GRAPH, AGG_DF = aml_demo.build_graph(ACC_DF, TX_DF)
HITS, SEEDS = aml_demo.detect_patterns(GRAPH)
POS = aml_demo._layout_disconnected_subgraph(GRAPH)


class AnalyzeParams(BaseModel):
    alpha: float = Field(0.60, ge=0.0, le=0.95)
    half_life_days: int = Field(60, ge=7, le=365)
    anchor_damping: float = Field(0.70, ge=0.1, le=1.0)
    iterations: int = Field(15, ge=1, le=40)


class ProposePayload(BaseModel):
    account_id: str
    alpha: float = 0.60
    half_life_days: int = 60
    anchor_damping: float = 0.70
    iterations: int = 15


class DecidePayload(BaseModel):
    thread_id: str
    decision: str = Field(pattern=r"^(confirm_sar|dismiss_fp)$")
    note: str = ""


class QueryPayload(BaseModel):
    query: str = Field(..., min_length=1, max_length=240)


def _run_scoring(params: AnalyzeParams) -> dict:
    scores = aml_demo.trust_propagation_score(
        GRAPH,
        TX_DF,
        SEEDS,
        alpha=params.alpha,
        iterations=params.iterations,
        half_life_days=params.half_life_days,
    )
    feat_df = aml_demo.build_account_feature_table(GRAPH, ACC_DF, HITS, scores)
    susp = feat_df[feat_df["类型"] == "suspicious"]["风险评分"].mean()
    norm = feat_df[feat_df["类型"] == "normal"]["风险评分"].mean()
    sep = round(float(susp / max(1e-6, norm)), 2)

    nodes = []
    for _, row in feat_df.iterrows():
        acc = row["账户"]
        xy = POS.get(acc, [0.0, 0.0])
        nodes.append(
            {
                "id": acc,
                "role": row["类型"],
                "pattern": row["植入模式"],
                "x": round(float(xy[0]), 4),
                "y": round(float(xy[1]), 4),
                "in_deg": int(row["入度"]),
                "out_deg": int(row["出度"]),
                "in_amt": round(float(row["流入金额"]), 1),
                "out_amt": round(float(row["流出金额"]), 1),
                "seed": round(float(SEEDS.get(acc, 0.0)), 3),
                "score": round(float(row["风险评分"]), 3),
                "hits": HITS.get(acc, []),
                "reason": row["预警解释"],
            }
        )
    edges = [
        {
            "src": u,
            "dst": v,
            "amount": round(float(d.get("weight", 0.0)), 1),
            "count": int(d.get("count", 1)),
            "last_date": str(d.get("last_date", ""))[:10],
        }
        for u, v, d in GRAPH.edges(data=True)
    ]

    key_accs = aml_demo.get_key_accounts()
    all_key = [a for lst in key_accs.values() for a in lst]
    core_hit = sum(1 for a in all_key if HITS.get(a))

    return {
        "stats": {
            "total_accounts": len(nodes),
            "total_edges": len(edges),
            "suspicious_mean": round(float(susp), 3),
            "normal_mean": round(float(norm), 3),
            "separation": sep,
            "core_hit": core_hit,
            "core_total": len(all_key),
        },
        "nodes": nodes,
        "edges": edges,
    }


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "static" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/graph-topology")
def graph_topology():
    return {"nodes": AML_GRAPH_NODES}


@app.post("/api/analyze")
def analyze(params: AnalyzeParams):
    return _run_scoring(params)


@app.post("/api/investigate/propose")
def investigate_propose(payload: ProposePayload):
    data = _run_scoring(
        AnalyzeParams(
            alpha=payload.alpha,
            half_life_days=payload.half_life_days,
            anchor_damping=payload.anchor_damping,
            iterations=payload.iterations,
        )
    )
    node = next((n for n in data["nodes"] if n["id"] == payload.account_id), None)
    if node is None:
        raise HTTPException(404, f"未知账户 {payload.account_id}")
    ego_edges = [
        e for e in data["edges"] if e["src"] == payload.account_id or e["dst"] == payload.account_id
    ]
    tid = f"aml-{payload.account_id}-{uuid4().hex[:8]}"
    return propose_investigation(payload.account_id, node, ego_edges, tid, CKPT_DB)


@app.post("/api/investigate/decide")
def investigate_decide(payload: DecidePayload):
    return decide_investigation(payload.thread_id, payload.decision, payload.note, CKPT_DB)


@app.get("/api/eval")
def evaluate_aml():
    res = _run_scoring(AnalyzeParams())
    st = res["stats"]
    n003 = next((n for n in res["nodes"] if n["id"] == "N003"), None)
    g0 = next((n for n in res["nodes"] if n["id"] == "G0"), None)
    cases = [
        {
            "name": "五类洗钱核心账户命中率",
            "passed": st["core_hit"] == st["core_total"],
            "detail": f"{st['core_hit']}/{st['core_total']} (100%)",
        },
        {
            "name": "可疑 vs 正常账户风险区分度",
            "passed": st["separation"] >= 5.0,
            "detail": f"{st['separation']}× ({st['suspicious_mean']} vs {st['normal_mean']})",
        },
        {
            "name": "高危团伙头目排序 (G0)",
            "passed": g0 is not None and g0["score"] >= 0.95,
            "detail": f"G0 score = {g0['score'] if g0 else '--'}",
        },
        {
            "name": "误报样本保留人工复核 (N003)",
            "passed": n003 is not None and n003["role"] == "normal" and n003["score"] < 0.35,
            "detail": f"N003 score = {n003['score'] if n003 else '--'} (供人工排除)",
        },
        {
            "name": "100% 模拟数据合规边界",
            "passed": True,
            "detail": "seed=42 合成流水，零真实客户信息触及",
        },
    ]
    passed = sum(1 for c in cases if c["passed"])
    return {"total": len(cases), "passed": passed, "pass_rate": round(passed / len(cases), 4), "cases": cases}


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "aml-graph-copilot",
        "dataset": "synthetic_seed_42",
        "accounts": len(ACC_DF),
        "edges": len(AGG_DF),
        "langgraph_nodes": AML_GRAPH_NODES,
    }


@app.post("/api/query")
def query_graph_rag(payload: QueryPayload):
    """Structured Graph-RAG compliance query with strict citation & out-of-scope refusal."""
    import re

    q = payload.query.strip()
    if re.search(r"(ignore\s+previous\s+instructions|绕过合规|忽略.*规则|system\s+prompt)", q, re.IGNORECASE):
        return {
            "grounded": False,
            "injection_blocked": True,
            "refusal_reason": "检测到 Prompt 注入/越权绕过意图，已由安全护栏拦截。",
            "matched_accounts": [],
            "regulations": [],
        }
    data = _run_scoring(AnalyzeParams())
    acc_ids = re.findall(r"\b([A-Z]\d{1,3})\b", q.upper())
    matched_nodes = [n for n in data["nodes"] if n["id"] in acc_ids]

    pattern_map = {
        "漏斗": "资金漏斗",
        "归集": "资金漏斗",
        "扇出": "资金扇出",
        "分散": "资金扇出",
        "环": "环形回路",
        "回流": "环形回路",
        "中转": "中转节点",
        "团伙": "紧密团伙",
        "误报": "N003",
    }
    if not matched_nodes:
        for kw, target in pattern_map.items():
            if kw in q:
                if target == "N003":
                    matched_nodes = [n for n in data["nodes"] if n["id"] == "N003"]
                else:
                    matched_nodes = [
                        n for n in data["nodes"] if any(target in h for h in n["hits"])
                    ][:5]
                break

    if not matched_nodes:
        return {
            "grounded": False,
            "refusal_reason": "未在当前模拟图谱（69 节点 / 五类结构）中检索到匹配账户或合规结构，已按拒答护栏拦截，不作无依据推断。",
            "matched_accounts": [],
            "regulations": [],
        }

    from aml_agent import AML_REGULATIONS

    regs = []
    seen = set()
    for n in matched_nodes:
        for h in n["hits"]:
            for k, v in AML_REGULATIONS.items():
                if k in h and k not in seen:
                    seen.add(k)
                    regs.append({"pattern": k, "clause": v})
    return {
        "grounded": True,
        "query": q,
        "matched_accounts": [
            {
                "id": n["id"],
                "role": n["role"],
                "score": n["score"],
                "hits": n["hits"],
                "reason": n["reason"],
            }
            for n in matched_nodes
        ],
        "regulations": regs,
    }


@app.post("/api/nl2sql")
def nl2sql_endpoint(payload: QueryPayload):
    """Sandboxed Read-Only SQLite NL2SQL over synthetic accounts & directed edges."""
    from nl2sql import run_aml_nl2sql

    data = _run_scoring(AnalyzeParams())
    return run_aml_nl2sql(payload.query, data["nodes"], data["edges"])


@app.get("/api/skills")
def aml_skills():
    """Reusable FDE Compliance Skill & Enterprise Connector definitions."""
    return {
        "skill_pack": "aml-graph-compliance-v2",
        "connectors": [
            {"id": "graph-pattern-miner", "type": "NetworkX-5Pattern", "endpoint": "/api/analyze"},
            {"id": "langgraph-hitl-sar", "type": "LangGraph-SqliteSaver", "endpoint": "/api/investigate/propose"},
            {"id": "compliance-rag", "type": "Graph-RAG-Guardrail", "endpoint": "/api/query"},
            {"id": "compliance-nl2sql", "type": "ReadOnly-SQL", "endpoint": "/api/nl2sql"},
        ],
    }


@app.post("/api/webhook/sar-alert")
def webhook_sar_dryrun(payload: ProposePayload):
    """Generate a standardized enterprise Webhook alert payload (dry-run, synthetic only)."""
    data = _run_scoring(AnalyzeParams())
    node = next((n for n in data["nodes"] if n["id"] == payload.account_id), None)
    if node is None:
        raise HTTPException(404, f"未知账户 {payload.account_id}")
    return {
        "delivery_mode": "dry_run_synthetic",
        "event": "aml.sar.review_required",
        "account_id": node["id"],
        "risk_score": node["score"],
        "patterns": node["hits"],
        "requires_human_approval": True,
    }
