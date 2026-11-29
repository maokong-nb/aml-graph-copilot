# Spec 001: AML Graph Copilot — Explainable Graph Risk & LangGraph HITL Compliance Workbench

## 1. Context & Problem Statement
Single-account threshold rules miss cross-account laundering topologies (funneling, fan-out, cycles, pass-through, dense rings), while black-box GNNs lack regulatory interpretability for compliance officers.

## 2. Goals & Non-Goals
- **Goals**:
  - Deterministic `seed=42` synthetic graph pipeline (`69` accounts, `125` simulated txns → `117` directed edges).
  - 5-pattern structural detector (`14/14` core hits) + 60-day time-decayed trust propagation (`>= 5.0×` risk separation).
  - 5-node LangGraph `StateGraph` (`SqliteSaver` + `interrupt()`) pausing at `hitl_compliance_review` for human SAR confirmation or false-positive dismissal (`N003`).
  - Dual Q&A: Graph-RAG compliance retrieval (`/api/query`) with out-of-scope refusal + Read-Only SQLite NL2SQL (`/api/nl2sql`).
- **Non-Goals / Compliance Boundary**:
  - Zero real client data accessed or exported; scores represent relative batch ranking, not probabilistic verdicts.

## 3. API Contracts
- `POST /api/analyze` → `{ stats, nodes, edges }`
- `POST /api/investigate/propose` → `{ status: "awaiting_review", thread_id, trace, proposal }`
- `POST /api/investigate/decide` → `{ status: "completed", sar_draft, sar_markdown }`
- `POST /api/query` → `{ grounded, matched_accounts, regulations, refusal_reason? }`
- `POST /api/nl2sql` → `{ sql, columns, rows, row_count, read_only_verified: true }`
- `GET /api/eval` → `5/5` compliance & accuracy gates.

## 4. Acceptance Criteria (CI Gate)
- `python -m pytest test_aml.py -q` must pass 100% on every push/PR (`ubuntu-latest`).
