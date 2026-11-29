"""Sandboxed Read-Only NL2SQL engine over synthetic AML accounts & directed edges."""
from __future__ import annotations

import re
import sqlite3
from typing import Any

_FORBIDDEN_SQL = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
    re.IGNORECASE,
)


def _validate_readonly_sql(sql: str) -> None:
    cleaned = sql.strip()
    if ";" in cleaned.rstrip(";"):
        raise ValueError("拦截多语句 SQL 注入风险")
    if not cleaned.upper().startswith("SELECT "):
        raise ValueError("只读护栏仅允许 SELECT 查询")
    if _FORBIDDEN_SQL.search(cleaned):
        raise ValueError("检测到高危写操作/DDL 关键字，已被只读护栏拦截")


def run_aml_nl2sql(query: str, nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> dict[str, Any]:
    """Translate a natural-language compliance question into read-only SQLite SQL and execute it."""
    q = query.strip()
    if _FORBIDDEN_SQL.search(q) or "删" in q or "DROP" in q.upper():
        return {
            "blocked": True,
            "read_only_verified": True,
            "sql": "",
            "safety_reason": "只读 NL2SQL 护栏已拦截写入/删库意图（仅允许 SELECT 查询）。",
            "columns": [],
            "rows": [],
            "row_count": 0,
        }

    # Build SQLite in-memory tables from live scored graph
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(
            "CREATE TABLE accounts (id TEXT PRIMARY KEY, role TEXT, pattern TEXT, in_deg INT, out_deg INT, in_amt REAL, out_amt REAL, seed REAL, score REAL)"
        )
        conn.execute(
            "CREATE TABLE edges (src TEXT, dst TEXT, amount REAL, count INT, last_date TEXT)"
        )
        conn.executemany(
            "INSERT INTO accounts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    n["id"], n["role"], n["pattern"], n["in_deg"], n["out_deg"],
                    n["in_amt"], n["out_amt"], n["seed"], n["score"],
                )
                for n in nodes
            ],
        )
        conn.executemany(
            "INSERT INTO edges VALUES (?, ?, ?, ?, ?)",
            [(e["src"], e["dst"], e["amount"], e["count"], e["last_date"]) for e in edges],
        )

        # Deterministic NL -> SQL synthesis
        acc_match = re.findall(r"\b([A-Z]\d{1,3})\b", q.upper())
        thr_match = re.search(r"(\d+(?:\.\d+)?)", q)

        if ("边" in q or "流出" in q or "转账" in q) and acc_match:
            acc = acc_match[0]
            sql = f"SELECT src, dst, amount, count, last_date FROM edges WHERE src = '{acc}' OR dst = '{acc}' ORDER BY amount DESC LIMIT 10"
        elif "统计" in q or "分布" in q or "数量" in q or "多少" in q:
            sql = "SELECT pattern, role, COUNT(*) AS cnt, ROUND(AVG(score), 3) AS avg_score FROM accounts GROUP BY pattern, role ORDER BY avg_score DESC"
        elif ("大于" in q or "超过" in q or ">" in q or "高风险" in q) and thr_match:
            val = float(thr_match.group(1))
            sql = f"SELECT id, role, pattern, score, in_amt, out_amt FROM accounts WHERE score >= {val} ORDER BY score DESC LIMIT 15"
        elif "误报" in q or "正常" in q:
            sql = "SELECT id, role, pattern, score, in_deg, out_deg FROM accounts WHERE role = 'normal' AND score > 0.15 ORDER BY score DESC LIMIT 10"
        else:
            sql = "SELECT id, role, pattern, score, in_amt, out_amt FROM accounts ORDER BY score DESC LIMIT 10"

        _validate_readonly_sql(sql)
        cur = conn.execute(sql)
        cols = [d[0] for d in cur.description]
        rows = [list(r) for r in cur.fetchall()]
        return {
            "blocked": False,
            "read_only_verified": True,
            "query": q,
            "sql": sql,
            "columns": cols,
            "rows": rows,
            "row_count": len(rows),
        }
    finally:
        conn.close()
