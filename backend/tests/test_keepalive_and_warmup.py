import time
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

import backend.main as main_mod


class TestKeepAliveAndWarmup(unittest.TestCase):
    def test_prewarm_ml_runtime_loads_models_and_reports_health(self):
        warmed = main_mod._prewarm_ml_runtime()
        self.assertTrue(warmed)
        self.assertTrue(main_mod._models_warmed)
        self.assertIsNone(main_mod._models_warmup_error)

        client = TestClient(main_mod.app)
        res = client.get("/health")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body.get("status"), "online")
        self.assertTrue(body.get("models_warmed"))
        self.assertIn("scheduler_running", body)
        self.assertIn("uptime_seconds", body)
        self.assertIn("no-store", res.headers.get("cache-control", ""))

    def test_cron_sync_live_uses_nonblocking_thread_offload(self):
        client = TestClient(main_mod.app)
        from backend.scraper.providers.cricapi_provider import cricapi_provider

        with (
            patch.object(cricapi_provider, "_cached_live_scores_time", 0.0, create=True),
            patch.object(cricapi_provider, "fetch_live_senior_scores", return_value=[]) as mock_fetch,
            patch.object(
                main_mod.ingestion_manager,
                "auto_discover_and_sync_live_matches",
                new=AsyncMock(return_value=["m_test_warm"]),
            ) as mock_disc,
        ):
            res = client.get("/api/cron/sync-live")

        self.assertEqual(res.status_code, 200)
        payload = res.json()
        self.assertEqual(payload.get("status"), "success")
        self.assertEqual(payload.get("updated_matches"), ["m_test_warm"])
        mock_fetch.assert_called_once_with(force=True)
        mock_disc.assert_awaited_once()

    def test_health_triggers_background_refresh_when_stale(self):
        client = TestClient(main_mod.app)
        from backend.scraper.providers.cricapi_provider import cricapi_provider

        class _RunningSched:
            running = True

        with (
            patch.object(main_mod.ingestion_manager, "scheduler", _RunningSched()),
            patch.object(cricapi_provider, "_cached_live_scores_time", time.time() - 120.0, create=True),
            patch.object(
                main_mod,
                "_background_cricapi_refresh_if_stale",
                new=AsyncMock(return_value=[]),
            ) as mock_bg,
        ):
            res = client.get("/api/health")

        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json().get("scheduler_running"))
        mock_bg.assert_awaited()


if __name__ == "__main__":
    unittest.main()
