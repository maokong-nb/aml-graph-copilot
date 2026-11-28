"""Unit & integration tests for AML Graph Copilot + LangGraph HITL SAR workflow."""
import unittest
from fastapi.testclient import TestClient

from server import app


class AMLGraphCopilotTests(unittest.TestCase):
    def test_analyze_baseline_and_separation(self):
        with TestClient(app) as client:
            res = client.post("/api/analyze", json={}).json()
            st = res["stats"]
            self.assertEqual(st["total_accounts"], 69)
            self.assertEqual(st["core_hit"], 14)
            self.assertEqual(st["core_total"], 14)
            self.assertGreaterEqual(st["separation"], 5.0)

    def test_eval_endpoint_all_pass(self):
        with TestClient(app) as client:
            ev = client.get("/api/eval").json()
            self.assertEqual(ev["passed"], ev["total"])
            self.assertEqual(ev["pass_rate"], 1.0)

    def test_langgraph_hitl_confirm_and_dismiss_n003(self):
        with TestClient(app) as client:
            p1 = client.post("/api/investigate/propose", json={"account_id": "G0"}).json()
            self.assertEqual(p1["status"], "awaiting_review")
            self.assertEqual(p1["trace"], ["graph_screen", "pattern_evidence", "compliance_rag_match"])
            d1 = client.post(
                "/api/investigate/decide",
                json={"thread_id": p1["thread_id"], "decision": "confirm_sar", "note": "团伙+环路确认"},
            ).json()
            self.assertEqual(d1["status"], "completed")
            self.assertEqual(d1["sar_draft"]["verdict"], "confirm_sar")

            p2 = client.post("/api/investigate/propose", json={"account_id": "N003"}).json()
            d2 = client.post(
                "/api/investigate/decide",
                json={"thread_id": p2["thread_id"], "decision": "dismiss_fp", "note": "正常中转误报排除"},
            ).json()
            self.assertEqual(d2["sar_draft"]["verdict"], "dismiss_fp")


if __name__ == "__main__":
    unittest.main()
