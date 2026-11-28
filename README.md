# AML Graph Copilot

**营业部可疑交易图识别与 LangGraph HITL 合规复核工作台**

> **数据合规声明**：本项目全程使用 `seed=42` 随机生成的合成模拟数据（69 个模拟账户、125 笔模拟流水、117 条聚合有向边），不涉及任何真实客户信息；模型与工作台输出仅用于方法验证与合规人员辅助复核，不构成自动定性。

## 核心能力
- **五类洗钱结构检测**（`aml_demo/aml_demo.py`）：资金漏斗、资金扇出、环形回路、中转节点、紧密团伙（14/14 预设核心账户命中）。
- **60 天半衰期时间衰减信任传播**：支持交互式调节传播系数 $\alpha$、半衰期与信任锚点抑制，可疑 vs 正常账户区分度达 **6.06×**。
- **LangGraph 5 节点 HITL 合规调查**（`aml_agent.py`）：`graph_screen → pattern_evidence → compliance_rag_match → hitl_compliance_review (interrupt) → finalize_sar_case`，支持合规官确认生成 SAR 初稿或排除误报（如 `N003`）。
- **FastAPI + 交互式 SVG 图谱工作台**（`server.py`、`static/index.html`）：支持 1-Hop 邻域穿透、Top 风险排序联动与 5/5 自动化合规评测（`/api/eval`）。

## 快速运行
```bash
pip install -r requirements.txt
python -m pytest test_aml.py -q
python -m uvicorn server:app --host 127.0.0.1 --port 8006
```
访问 `http://127.0.0.1:8006/`。
