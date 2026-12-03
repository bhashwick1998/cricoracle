import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import aiosqlite

from backend.database.db import init_db
from backend.engine.self_learning_engine import (
    get_continuous_learning_summary,
    process_completed_match_learning,
)
from backend.ml.auto_retrain_pipeline import (
    backup_artifacts,
    evaluate_retrain_gate,
    resolve_cutoff_date,
    restore_artifacts,
)
from backend.ml.evaluate_stage3_scores import resolve_cricsheet_zip_dir
from backend.scraper.providers.cricapi_provider import CricApiSquadProvider


class _MockResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class _RecordingClient:
    def __init__(self, payload: dict):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get(self, *args, **kwargs):
        return _MockResponse(200, self._payload)


class TestAutoLearningAndRetrain(unittest.TestCase):
    def test_cricapi_completion_triggers_self_learning_idempotently(self):
        provider = CricApiSquadProvider(api_key="paid-key-auto-learn", fallback_key="free-key")

        async def _scenario():
            with tempfile.TemporaryDirectory() as tmpdir:
                db_path = Path(tmpdir) / "learn.db"
                with patch("backend.database.db.DB_PATH", db_path):
                    await init_db()
                conn = await aiosqlite.connect(str(db_path))
                conn.row_factory = aiosqlite.Row
                try:
                    await conn.execute(
                        "INSERT INTO teams (id, name, short_name, color, elo_home, elo_away_sena) VALUES "
                        "('SA', 'South Africa', 'SA', '#16A34A', 1550.0, 1500.0), "
                        "('BAN', 'Bangladesh', 'BAN', '#047857', 1480.0, 1440.0)"
                    )
                    await conn.execute(
                        "INSERT INTO venues (id, name, city, country, region_cluster, pitch_type, avg_first_innings_score_t20) "
                        "VALUES ('centurion', 'SuperSport Park', 'Centurion', 'South Africa', 'sena', 'bouncy', 175)"
                    )
                    await conn.execute(
                        """
                        INSERT INTO matches (
                            id, series_name, format, team_a_id, team_b_id, venue_id,
                            scheduled_start, state, current_innings, innings_1_score, current_score,
                            p0_pre_match, p_team_a, p_team_b
                        ) VALUES (
                            'm_auto_learn_t20', 'SA vs BAN 1st T20I', 'T20I', 'SA', 'BAN', 'centurion',
                            '2026-12-01T16:00:00Z', 'LIVE_BALL_BY_BALL', 2, 200, 175,
                            62.0, 75.0, 25.0
                        )
                        """
                    )
                    await conn.commit()

                    payload = {
                        "status": "success",
                        "info": {"hitsToday": 12, "hitsLimit": 2000},
                        "data": [
                            {
                                "id": "cid-sa-ban-t20",
                                "series": "Bangladesh tour of South Africa 2026",
                                "matchType": "t20",
                                "ms": "result",
                                "status": "South Africa won by 25 runs",
                                "dateTimeGMT": "2026-12-01T16:00:00Z",
                                "t1": "South Africa [RSA]",
                                "t2": "Bangladesh [BAN]",
                                "t1s": "200/5 (20)",
                                "t2s": "175/9 (20)",
                            }
                        ],
                    }

                    with patch(
                        "backend.scraper.providers.cricapi_provider.httpx.Client",
                        side_effect=lambda *a, **kw: _RecordingClient(payload),
                    ):
                        await provider.sync_live_senior_mens_matches(conn)

                    summary = await get_continuous_learning_summary(conn)
                    dup_res = await process_completed_match_learning("m_auto_learn_t20", conn, force=False)
                    async with conn.execute("SELECT elo_home FROM teams WHERE id = 'SA'") as tcur:
                        sa_elo = float((await tcur.fetchone())[0])
                    async with conn.execute("SELECT avg_first_innings_score_t20 FROM venues WHERE id = 'centurion'") as vcur:
                        v_par = float((await vcur.fetchone())[0])
                    return summary, dup_res, sa_elo, v_par
                finally:
                    await conn.close()

        summary, dup_res, sa_elo, v_par = asyncio.run(_scenario())
        self.assertEqual(summary["total_matches_learned"], 1)
        self.assertGreater(sa_elo, 1550.0)
        self.assertAlmostEqual(v_par, 177.0, places=1)
        self.assertEqual(dup_res["status"], "already_processed")
        log_row = summary["recent_learning_events"][0]
        self.assertEqual(log_row["match_id"], "m_auto_learn_t20")
        self.assertEqual(log_row["winning_team_id"], "SA")

    def test_self_learning_handles_unseeded_teams_and_draws_cleanly(self):
        async def _scenario():
            with tempfile.TemporaryDirectory() as tmpdir:
                db_path = Path(tmpdir) / "draw.db"
                with patch("backend.database.db.DB_PATH", db_path):
                    await init_db()
                conn = await aiosqlite.connect(str(db_path))
                conn.row_factory = aiosqlite.Row
                try:
                    await conn.execute(
                        """
                        INSERT INTO matches (
                            id, series_name, format, team_a_id, team_b_id, venue_id,
                            scheduled_start, state, p0_pre_match, p_team_a, p_team_b, p_draw, match_status_text
                        ) VALUES (
                            'm_draw_test', 'NAM vs NEP Test', 'TEST', 'NAM', 'NEP', 'unknown_venue',
                            '2026-12-01T08:00:00Z', 'COMPLETED', 50.0, 0.0, 0.0, 100.0, 'Match drawn'
                        )
                        """
                    )
                    await conn.commit()
                    return await process_completed_match_learning("m_draw_test", conn)
                finally:
                    await conn.close()

        res = asyncio.run(_scenario())
        self.assertEqual(res["status"], "success")
        self.assertIsNone(res["winning_team_id"])
        self.assertEqual(res["metrics"]["actual_outcome"], 0.5)

    def test_retrain_gate_pass_regression_and_rollback(self):
        base = {
            "formats": {
                "T20I": {
                    "inn1": {"0.5": {"n": 40, "n_sc": 40, "win_ll": 0.54, "brier": 0.18, "sc_mae": 22.0}},
                    "inn2_chase": {"0.5": {"n": 40, "win_ll": 0.45, "brier": 0.15}},
                }
            },
            "test_multi_innings": {"overall": {"n": 30, "rps": 0.17}},
        }
        good_cand = {
            "formats": {
                "T20I": {
                    "inn1": {"0.5": {"n": 40, "n_sc": 40, "win_ll": 0.53, "brier": 0.178, "sc_mae": 21.5}},
                    "inn2_chase": {"0.5": {"n": 40, "win_ll": 0.455, "brier": 0.151}},
                }
            },
            "test_multi_innings": {"overall": {"n": 30, "rps": 0.168}},
            "replay_nz_ind_2026_t20_1": {"available": True, "max_non_wkt_jump_pct": 12.5},
        }
        ok, reasons = evaluate_retrain_gate(base, good_cand)
        self.assertTrue(ok, msg=reasons)

        bad_cand = {
            "formats": {
                "T20I": {
                    "inn1": {"0.5": {"n": 40, "n_sc": 40, "win_ll": 0.62, "brier": 0.22, "sc_mae": 26.0}},
                }
            },
            "replay_nz_ind_2026_t20_1": {"available": True, "max_non_wkt_jump_pct": 31.0},
        }
        bad_ok, bad_reasons = evaluate_retrain_gate(base, bad_cand)
        self.assertFalse(bad_ok)
        self.assertGreaterEqual(len(bad_reasons), 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            artifact = root / "stage4_calibrator_v1.pkl"
            bak_dir = root / "bak"
            artifact.write_bytes(b"original-model-bytes")
            saved = backup_artifacts([artifact], bak_dir)
            artifact.write_bytes(b"corrupted-candidate-bytes")
            restore_artifacts(saved, [artifact])
            self.assertEqual(artifact.read_bytes(), b"original-model-bytes")

    def test_resolve_cricsheet_zip_dir_and_cutoff_env_override(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.dict(os.environ, {"CRICSHEET_ZIP_DIR": tmpdir}):
                self.assertEqual(resolve_cricsheet_zip_dir(), Path(tmpdir))
                cutoff = resolve_cutoff_date(Path(tmpdir), cutoff_date="2025-07-01")
                self.assertEqual(cutoff, "2025-07-01")
                with patch("backend.ml.auto_retrain_pipeline.detect_latest_archive_date", return_value="2026-10-01"):
                    auto_cutoff = resolve_cutoff_date(Path(tmpdir), cutoff_date="auto", rolling_holdout_days=120)
                    self.assertEqual(auto_cutoff, "2026-06-03")


if __name__ == "__main__":
    unittest.main()
