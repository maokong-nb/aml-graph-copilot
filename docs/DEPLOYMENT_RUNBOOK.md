# FDE 企业私有化部署与运维手册 (Deployment & Ops Runbook)

## 1. 容器化与 Kubernetes 部署
```bash
docker build -t aml-graph-copilot:latest .
kubectl apply -f k8s/deployment.yaml
kubectl rollout status deployment/aml-graph-copilot
```

## 2. 健康检查与安全护栏核验
- **Liveness / Readiness**：`GET /api/health` 返回 `200 OK` 与合成图谱规模（69 账户 / 117 边）。
- **自动化合规评测**：`GET /api/eval` 校验 `5/5`（100%）通过。
- **只读 NL2SQL 与注入防御**：`POST /api/nl2sql` 仅放行 `SELECT`；`POST /api/query` 拦截越界与 Prompt 注入请求。

## 3. 故障排查与数据合规
- 检查点持久化：`aml_lg_ckpt.db`（LangGraph `SqliteSaver`），支持服务重启后通过 `thread_id` 恢复 HITL 审批上下文。
- 严禁接入未脱敏真实生产客户交易库；所有测试与演示严格限定 `seed=42` 合成流水。
