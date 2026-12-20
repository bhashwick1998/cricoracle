"""
Regression test suite verifying P0/P1 fixes from the System Bug Audit Report:
- Batch 1: Fresh DB schema/indexes/model_learning_logs, logger import, admin auth endpoint,
  optimization benchmark non-blocking/auth guard, ?force=true auth guard.
- Batch 2: Stage 4 Test Inn 1/3/4 & ties & declined follow-on, WinWiz TEST Inn 1 sum & DLS tie,
  Stage 3 toss sign & pre-toss symmetry, cricket_rules chase winner & abandonment,
  self_learning abandonment skip & no T20 stat corruption on ODI/TEST.
- Batch 3: CricAPI declared scores/DLS, CricDataManager parse_score_string,
  FailoverScraper senior international filter & Test 4-innings parsing, Cricbuzz score parser.
"""

import asyncio
import os
import sqlite3
import tempfile
import time
import unittest

import aiosqlite
from fastapi.testclient import TestClient

from backend.database import db as db_mod
from backend.engine.cricapi_match_parser import CricApiMatchParser
from backend.engine.cricket_rules import evaluate_match_completion
from backend.engine.self_learning_engine import process_completed_match_learning
from backend.engine.stage3_ground_pitch_model import compute_stage3_dual_first_innings_projections
from backend.engine.stage3_xi_locked import run_vectorized_pre_match_simulation
from backend.engine.stage4_live import calculate_stage4_live
from backend.engine.winwiz_engine import calculate_winwiz_live_probability, detect_live_restrictions_and_dls
from backend.main import app, ADMIN_AUTH_TOKEN
from backend.scraper.cricdata_manager import CricDataManager
from backend.scraper.providers.cricbuzz_score_api import CricbuzzScoreApi
from backend.scraper.providers.failover_scraper import FailoverScraper, is_senior_mens_international


_DUMMY_BATTER = {"id": "b1", "name": "Batter 1", "role": "batter", "batting_hand": "right", "t20_batting_avg": 36.0, "t20_batting_sr": 132.0}
_DUMMY_NON_STRIKER = {"id": "b2", "name": "Batter 2", "role": "batter", "batting_hand": "left", "t20_batting_avg": 34.0, "t20_batting_sr": 128.0}
_DUMMY_BOWLER = {"id": "bw1", "name": "Bowler 1", "role": "bowler", "bowling_style": "RF", "t20_economy": 7.6}


class TestBatch1InfraAndSecurity(unittest.TestCase):
    def test_fresh_db_init_has_unique_indexes_and_learning_logs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            test_db = os.path.join(tmpdir, "fresh.db")
            orig_path = db_mod.DB_PATH
            db_mod.DB_PATH = test_db
            conn = None
            try:
                asyncio.run(db_mod.init_db())
                conn = sqlite3.connect(test_db)
                cur = conn.cursor()

                # model_learning_logs table must exist on fresh DB
                cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='model_learning_logs'")
                self.assertIsNotNone(cur.fetchone())

                # ON CONFLICT(match_id, player_id) must succeed without OperationalError
                cur.execute(
                    "INSERT INTO match_squads (match_id, team_id, player_id, is_confirmed_xi) VALUES ('m1', 'IND', 'p1', 1)"
                )
                cur.execute(
                    "INSERT INTO match_squads (match_id, team_id, player_id, is_confirmed_xi) VALUES ('m1', 'IND', 'p1', 1) "
                    "ON CONFLICT(match_id, player_id) DO UPDATE SET is_confirmed_xi = excluded.is_confirmed_xi"
                )

                # player_aliases unique index on (cricsheet_id, LOWER(alias)) must exist
                cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='player_aliases' AND name='idx_player_aliases_unique'"
                )
                self.assertIsNotNone(cur.fetchone())
            finally:
                if conn is not None:
                    conn.close()
                db_mod.DB_PATH = orig_path

    def test_init_db_deduplicates_legacy_duplicates_without_integrity_error(self):
        """Reproduces Render startup failure where existing DB already had duplicate player_aliases & match_squads."""
        with tempfile.TemporaryDirectory() as tmpdir:
            legacy_db = os.path.join(tmpdir, "legacy.db")
            orig_path = db_mod.DB_PATH
            db_mod.DB_PATH = legacy_db
            conn = None
            try:
                # Create legacy tables with duplicate rows BEFORE unique indexes exist
                conn = sqlite3.connect(legacy_db)
                conn.executescript("""
                    CREATE TABLE player_aliases (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        cricsheet_id TEXT NOT NULL,
                        alias TEXT NOT NULL,
                        country TEXT
                    );
                    INSERT INTO player_aliases (cricsheet_id, alias, country) VALUES
                        ('p_vk', 'Virat Kohli', 'IND'),
                        ('p_vk', 'virat kohli', 'IND'),
                        ('p_vk', 'VIRAT KOHLI', 'IND');
                    CREATE TABLE match_squads (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        match_id TEXT NOT NULL,
                        team_id TEXT NOT NULL,
                        player_id TEXT NOT NULL,
                        is_in_squad INTEGER NOT NULL DEFAULT 1,
                        is_probable_xi INTEGER NOT NULL DEFAULT 0,
                        is_confirmed_xi INTEGER NOT NULL DEFAULT 0
                    );
                    INSERT INTO match_squads (match_id, team_id, player_id, is_confirmed_xi) VALUES
                        ('m_dup', 'IND', 'p_vk', 0),
                        ('m_dup', 'IND', 'p_vk', 1);
                """)
                conn.commit()
                conn.close()
                conn = None

                # init_db() must NOT raise sqlite3.IntegrityError on legacy duplicates
                asyncio.run(db_mod.init_db())

                conn = sqlite3.connect(legacy_db)
                cur = conn.cursor()
                cur.execute("SELECT COUNT(*) FROM player_aliases WHERE cricsheet_id = 'p_vk'")
                self.assertEqual(cur.fetchone()[0], 1)
                cur.execute("SELECT COUNT(*), MAX(is_confirmed_xi) FROM match_squads WHERE match_id = 'm_dup' AND player_id = 'p_vk'")
                row = cur.fetchone()
                self.assertEqual(row[0], 1)
                self.assertEqual(row[1], 1)
            finally:
                if conn is not None:
                    conn.close()
                db_mod.DB_PATH = orig_path

    def test_public_api_hides_live_commentary_while_admin_receives_it(self):
        from backend.main import _redact_match_detail_for_public, _sanitize_event_text_for_public

        sample = {
            "view": "full",
            "match": {
                "id": "m_comm_test",
                "state": "LIVE_BALL_BY_BALL",
                "last_event_description": "14.2 Starc to Kohli, FOUR, driven crisply through covers",
                "pitch_report": "Dry turning deck with rough outside off",
            },
            "deliveries": [
                {
                    "id": 1,
                    "innings": 1,
                    "over": 14,
                    "ball": 2,
                    "score_after": 112,
                    "wickets_after": 2,
                    "p_team_a_after": 61.5,
                    "wpa": 2.4,
                    "commentary": "Starc to Kohli, FOUR, driven crisply through covers",
                }
            ],
            "live_pitch_evaluation": {
                "classified_pitch_type": "dusty",
                "seam_index": 3.2,
                "turn_index": 8.1,
                "bounce_index": 5.0,
                "nlp_detected_keywords": ["gripping", "sharp turn"],
                "pitch_report_excerpt": "Ball gripping and turning sharply",
                "approaches": {
                    "approach_1_telemetry": {"classified": "dusty"},
                    "approach_2_nlp": {"classified": "dusty"},
                    "approach_3_bayesian": {"classified": "dusty"},
                },
            },
            "weather_report": {
                "dew_intelligence": {
                    "dew_detected": True,
                    "diagnostic_evidence": ["RH 84%", "Commentary NLP: wet ball towel mention"],
                }
            },
            "nlp_intelligence": {"overall_summary": "raw commentary parsed"},
        }

        redacted = _redact_match_detail_for_public(sample)
        # Raw commentary is stripped for public users
        self.assertIsNone(redacted["match"]["last_event_description"])
        self.assertNotIn("pitch_report", redacted["match"])
        self.assertIsNone(redacted["deliveries"][0]["commentary"])
        self.assertEqual(redacted["live_pitch_evaluation"]["nlp_detected_keywords"], [])
        self.assertIsNone(redacted["live_pitch_evaluation"]["pitch_report_excerpt"])
        self.assertNotIn("approach_2_nlp", redacted["live_pitch_evaluation"]["approaches"])
        self.assertIsNone(redacted["nlp_intelligence"])
        self.assertEqual(redacted["weather_report"]["dew_intelligence"]["diagnostic_evidence"], ["RH 84%"])
        # Calculated numeric outputs remain completely intact for users
        self.assertEqual(redacted["deliveries"][0]["score_after"], 112)
        self.assertEqual(redacted["deliveries"][0]["wpa"], 2.4)
        self.assertEqual(redacted["live_pitch_evaluation"]["turn_index"], 8.1)
        # Official result strings are still allowed through
        self.assertEqual(_sanitize_event_text_for_public("India won by 5 wickets"), "India won by 5 wickets")
        # Original cached payload was NOT mutated
        self.assertIsNotNone(sample["deliveries"][0]["commentary"])

        # Admin request bypasses public cache control header
        client = TestClient(app)
        r_admin = client.get("/api/matches", headers={"X-Admin-Auth": ADMIN_AUTH_TOKEN})
        self.assertEqual(r_admin.status_code, 200)
        self.assertIn("no-store", r_admin.headers.get("cache-control", ""))

    def test_admin_verify_and_force_guards(self):
        client = TestClient(app)

        # Invalid credentials -> 401
        r_bad = client.post("/api/admin/verify", json={"username": "wrong", "password": "wrong"})
        self.assertEqual(r_bad.status_code, 401)

        # Valid JSON credentials -> 200
        u_ok, p_ok = ADMIN_AUTH_TOKEN.split(":", 1) if ":" in ADMIN_AUTH_TOKEN else (ADMIN_AUTH_TOKEN, "")
        r_ok = client.post("/api/admin/verify", json={"username": u_ok, "password": p_ok})
        self.assertEqual(r_ok.status_code, 200)
        self.assertTrue(r_ok.json().get("ok"))

        # Valid X-Admin-Auth header -> 200
        r_hdr = client.post("/api/admin/verify", headers={"X-Admin-Auth": ADMIN_AUTH_TOKEN})
        self.assertEqual(r_hdr.status_code, 200)

        # Anonymous ?force=true on CricAPI routes & recalculate=true on benchmark -> 401
        for path in [
            "/api/cricapi/fixtures?force=true",
            "/api/cricapi/live?force=true",
            "/api/cricapi/match/some-id/playing-xi?force=true",
            "/api/score-parameters/optimization-benchmark?recalculate=true",
        ]:
            resp = client.get(path)
            self.assertEqual(resp.status_code, 401, f"Expected 401 for anonymous {path}, got {resp.status_code}")

    def test_optimization_benchmark_is_fast_and_non_blocking(self):
        client = TestClient(app)
        t0 = time.perf_counter()
        resp = client.get("/api/score-parameters/optimization-benchmark")
        elapsed = time.perf_counter() - t0
        self.assertEqual(resp.status_code, 200)
        self.assertLess(elapsed, 15.0)
        body = resp.json()
        self.assertIn("T20I", body)
        self.assertIn("ODI", body)
        self.assertIn("TEST", body)


class TestBatch2PredictionEngineAndRules(unittest.TestCase):
    def test_stage4_test_innings1_no_nameerror_and_valid_sum(self):
        res = calculate_stage4_live(
            innings=1,
            score=185,
            wickets=4,
            overs=58,
            balls=2,
            target=None,
            striker=_DUMMY_BATTER,
            non_striker=_DUMMY_NON_STRIKER,
            bowler=_DUMMY_BOWLER,
            team_a_batting=True,
            p0_pre_match=52.0,
            previous_p_team_a=52.0,
            dugout_players=[_DUMMY_BATTER] * 5,
            bowlers_list=[_DUMMY_BOWLER] * 5,
            team_a="AUS",
            team_b="ENG",
            match_format="TEST",
            live_pitch_type="green",
            match_day=1,
            overs_lost=12.0,
            commentary="Rain stops play - covers on",
        )
        total = res["p_team_a"] + res["p_team_b"] + res["p_draw"]
        self.assertAlmostEqual(total, 100.0, delta=0.5)
        self.assertGreaterEqual(res["p_team_a"], 0.0)
        self.assertGreaterEqual(res["p_team_b"], 0.0)
        self.assertGreaterEqual(res["p_draw"], 0.0)

    def test_stage4_test_innings3_declined_follow_on_and_bounds(self):
        # Team A scored 500, Team B scored 250 (lead 250 >= 200), Team A DECLINED follow-on and bats 3rd!
        res = calculate_stage4_live(
            innings=3,
            score=120,
            wickets=2,
            overs=35,
            balls=0,
            target=None,
            striker=_DUMMY_BATTER,
            non_striker=_DUMMY_NON_STRIKER,
            bowler=_DUMMY_BOWLER,
            team_a_batting=True,
            p0_pre_match=55.0,
            previous_p_team_a=65.0,
            dugout_players=[_DUMMY_BATTER] * 6,
            bowlers_list=[_DUMMY_BOWLER] * 5,
            team_a="AUS",
            team_b="ENG",
            match_format="TEST",
            live_pitch_type="flat",
            match_day=3,
            innings_1_score=500,
            innings_2_score=250,
            is_follow_on=False,
        )
        # Team A leads by 370 runs with 8 wickets in hand -> Team A must be heavily favored over Team B
        self.assertGreater(res["p_team_a"], res["p_team_b"])
        self.assertAlmostEqual(res["p_team_a"] + res["p_team_b"] + res["p_draw"], 100.0, delta=0.5)

    def test_stage4_test_innings4_terminal_states(self):
        # Target reached in 4th innings by Team B -> 0 / 100 / 0
        res_won = calculate_stage4_live(
            innings=4,
            score=210,
            wickets=6,
            overs=62,
            balls=4,
            target=210,
            striker=_DUMMY_BATTER,
            non_striker=_DUMMY_NON_STRIKER,
            bowler=_DUMMY_BOWLER,
            team_a_batting=False,
            p0_pre_match=50.0,
            previous_p_team_a=15.0,
            dugout_players=[_DUMMY_BATTER] * 3,
            bowlers_list=[_DUMMY_BOWLER] * 5,
            team_a="IND",
            team_b="AUS",
            match_format="TEST",
            match_day=5,
        )
        self.assertEqual(res_won["p_team_a"], 0.0)
        self.assertEqual(res_won["p_team_b"], 100.0)
        self.assertEqual(res_won["p_draw"], 0.0)

        # All out short of target -> Defending Team A gets 100 / 0 / 0
        res_out = calculate_stage4_live(
            innings=4,
            score=190,
            wickets=10,
            overs=68,
            balls=0,
            target=210,
            striker=_DUMMY_BATTER,
            non_striker=_DUMMY_NON_STRIKER,
            bowler=_DUMMY_BOWLER,
            team_a_batting=False,
            p0_pre_match=50.0,
            previous_p_team_a=80.0,
            dugout_players=[],
            bowlers_list=[_DUMMY_BOWLER] * 5,
            team_a="IND",
            team_b="AUS",
            match_format="TEST",
            match_day=5,
        )
        self.assertEqual(res_out["p_team_a"], 100.0)
        self.assertEqual(res_out["p_team_b"], 0.0)
        self.assertEqual(res_out["p_draw"], 0.0)

    def test_stage4_limited_overs_exact_tie_is_50_50(self):
        res_tie = calculate_stage4_live(
            innings=2,
            score=175,
            wickets=10,
            overs=20,
            balls=0,
            target=176,
            striker=_DUMMY_BATTER,
            non_striker=_DUMMY_NON_STRIKER,
            bowler=_DUMMY_BOWLER,
            team_a_batting=False,
            p0_pre_match=60.0,
            previous_p_team_a=55.0,
            dugout_players=[],
            bowlers_list=[_DUMMY_BOWLER] * 5,
            team_a="IND",
            team_b="SA",
            match_format="T20I",
        )
        self.assertEqual(res_tie["p_team_a"], 50.0)
        self.assertEqual(res_tie["p_team_b"], 50.0)

    def test_winwiz_test_inn1_sums_to_100_and_non_dls_not_concluded_as_dls(self):
        # TEST Innings 1 probability sum must equal 100%
        res_test = calculate_winwiz_live_probability(
            match_data={
                "format": "TEST",
                "team_a_id": "AUS",
                "team_b_id": "ENG",
                "current_innings": 1,
                "current_score": 210,
                "current_wickets": 3,
                "current_overs": 65.0,
                "day_number": 1,
            },
            team_a_batting=True,
            p0_pre_match=55.0,
        )
        self.assertAlmostEqual(
            res_test["p_team_a"] + res_test["p_team_b"] + res_test["p_draw"],
            100.0,
            delta=0.5,
        )

        # Bare "won by" in status without DLS phrasing must NOT flag DLS conclusion
        r_non_dls = detect_live_restrictions_and_dls(
            {
                "format": "ODI",
                "team_a_id": "IND",
                "team_b_id": "AUS",
                "innings_1_score": 279,
                "current_innings": 2,
                "current_score": 250,
                "current_wickets": 5,
                "current_overs": 42.0,
                "target_runs": 280,
                "match_status_text": "India won by 5 wickets in the previous match",
            }
        )
        self.assertFalse(r_non_dls["is_officially_concluded"])

        # Exact DLS tie (score == computed DLS par) -> 50/50 instead of 0/100
        probe = detect_live_restrictions_and_dls(
            {
                "format": "ODI",
                "team_a_id": "IND",
                "team_b_id": "AUS",
                "innings_1_score": 280,
                "current_innings": 2,
                "current_score": 150,
                "current_wickets": 4,
                "current_overs": 30.0,
                "overs_lost": 20.0,
            }
        )
        exact_par = probe["dls_par_score"]
        self.assertIsNotNone(exact_par)
        res_dls_tie = calculate_winwiz_live_probability(
            match_data={
                "format": "ODI",
                "team_a_id": "IND",
                "team_b_id": "AUS",
                "innings_1_score": 280,
                "current_innings": 2,
                "current_score": exact_par,
                "current_wickets": 4,
                "current_overs": 30.0,
                "overs_lost": 20.0,
                "match_status_text": "Match tied (DLS method) - Rain stops play",
            },
            team_a_batting=False,
            p0_pre_match=55.0,
        )
        self.assertEqual(res_dls_tie["p_team_a"], 50.0)
        self.assertEqual(res_dls_tie["p_team_b"], 50.0)

    def test_stage3_toss_sign_and_pre_toss_symmetry(self):
        # In stage3_xi_locked: positive cricsheet_toss_edge (in pct points, e.g. +8 vs -8)
        # when Team A bats first must increase Team A win probability
        p_neg, _, _, _ = run_vectorized_pre_match_simulation(
            base_par=170,
            dew_factor=0.0,
            team_a_bat=60.0,
            team_a_bowl=60.0,
            team_b_bat=60.0,
            team_b_bowl=60.0,
            team_a_pitch_adapt=75.0,
            team_b_pitch_adapt=75.0,
            cricsheet_toss_edge=-12.0,
            team_a_bats_first=True,
            match_format="T20I",
        )
        p_pos, _, _, _ = run_vectorized_pre_match_simulation(
            base_par=170,
            dew_factor=0.0,
            team_a_bat=60.0,
            team_a_bowl=60.0,
            team_b_bat=60.0,
            team_b_bowl=60.0,
            team_a_pitch_adapt=75.0,
            team_b_pitch_adapt=75.0,
            cricsheet_toss_edge=+12.0,
            team_a_bats_first=True,
            match_format="T20I",
        )
        self.assertGreater(p_pos, p_neg)

        # In stage3_ground_pitch_model: swapping Team A and Team B pre-toss must give exact mirror probabilities
        xi_dummy_a = [{"id": f"a{i}", "name": f"Player A{i}", "role": "bowler" if i >= 7 else "batter"} for i in range(11)]
        xi_dummy_b = [{"id": f"b{i}", "name": f"Player B{i}", "role": "bowler" if i >= 7 else "batter"} for i in range(11)]
        res_ab = compute_stage3_dual_first_innings_projections(
            fmt="ODI",
            team_a_id="IND",
            team_b_id="AUS",
            xi_a=xi_dummy_a,
            xi_b=xi_dummy_b,
            venue_name="Melbourne Cricket Ground",
            city="Melbourne",
        )
        res_ba = compute_stage3_dual_first_innings_projections(
            fmt="ODI",
            team_a_id="AUS",
            team_b_id="IND",
            xi_a=xi_dummy_b,
            xi_b=xi_dummy_a,
            venue_name="Melbourne Cricket Ground",
            city="Melbourne",
        )
        self.assertAlmostEqual(
            res_ab["p0_team_a"] + res_ba["p0_team_a"],
            100.0,
            delta=0.2,
        )

    def test_stage3_country_code_lookup_cross_format_prior_and_regional_bowling(self):
        from backend.engine.render_analytics_bridge import resolve_render_player_id
        from backend.engine.stage3_ground_pitch_model import (
            classify_cricket_region,
            compute_stage3_xi_score_features,
            load_stage3_calibrated_priors,
        )

        # 2-letter ISO codes (SA, NZ, SL, WI) must resolve players stored under full country names
        self.assertIsNotNone(resolve_render_player_id("Quinton de Kock", "SA"))
        self.assertIsNotNone(resolve_render_player_id("Tristan Stubbs", "SA"))
        self.assertIsNotNone(resolve_render_player_id("Dewald Brevis", "SA"))

        # Regional classification and calibrated me_bowl_region priors exist across formats
        self.assertEqual(classify_cricket_region("SA"), "SENA")
        self.assertEqual(classify_cricket_region("IND"), "SUBCONTINENT")
        self.assertEqual(classify_cricket_region("WI"), "OTHER")
        priors = load_stage3_calibrated_priors()
        for fmt in ("ODI", "T20I", "TEST"):
            self.assertIn("me_bowl_region", priors[fmt])
            self.assertGreater(len(priors[fmt]["me_bowl_region"]), 5)

        # Cross-format emerging-player prior: Dewald Brevis (0 ODI Cricsheet balls, strong T20 record)
        # must produce higher xi_bat_strength than an unknown debutant placeholder
        xi_with_emerging_stars = [
            {"id": "qdk", "name": "Quinton de Kock", "team_id": "SA", "role": "wicket_keeper"},
            {"id": "db", "name": "Dewald Brevis", "team_id": "SA", "role": "middle_order_batter"},
            {"id": "ts", "name": "Tristan Stubbs", "team_id": "SA", "role": "finisher"},
        ] + [{"id": f"sa_{i}", "name": f"Unknown SA {i}", "team_id": "SA", "role": "bowler" if i >= 7 else "batter"} for i in range(3, 11)]
        xi_unknowns = [
            {"id": f"unk_{i}", "name": f"Unknown SA {i}", "team_id": "SA", "role": "bowler" if i >= 7 else "batter"}
            for i in range(11)
        ]
        xi_ban = [{"id": f"ban_{i}", "name": f"Unknown BAN {i}", "team_id": "BAN", "role": "bowler" if i >= 7 else "batter"} for i in range(11)]
        f_stars = compute_stage3_xi_score_features(
            fmt="ODI", bat_team_id="SA", bowl_team_id="BAN",
            bat_xi=xi_with_emerging_stars, bowl_xi=xi_ban,
            venue_name="St George's Park, Gqeberha", city="Gqeberha",
        )
        f_unk = compute_stage3_xi_score_features(
            fmt="ODI", bat_team_id="SA", bowl_team_id="BAN",
            bat_xi=xi_unknowns, bowl_xi=xi_ban,
            venue_name="St George's Park, Gqeberha", city="Gqeberha",
        )
        self.assertEqual(f_stars["host_region"], "SENA")
        self.assertIn("me_bowl_region_adj", f_stars)
        self.assertGreater(f_stars["xi_bat_strength"], f_unk["xi_bat_strength"])

    def test_cricket_rules_team_a_chasing_and_abandonment(self):
        # Team A won toss, fielded first -> Team A is chasing in 2nd innings (no batting_team_id column in DB)
        res_chase = evaluate_match_completion(
            {
                "format": "T20I",
                "state": "LIVE_BALL_BY_BALL",
                "team_a_id": "IND",
                "team_b_id": "AUS",
                "team_a_name": "India",
                "team_b_name": "Australia",
                "toss_winner_id": "IND",
                "toss_decision": "field",
                "current_innings": 2,
                "current_score": 182,
                "current_wickets": 4,
                "current_overs": 18.4,
                "target_runs": 180,
            }
        )
        self.assertTrue(res_chase["is_completed"])
        self.assertEqual(res_chase["winning_team_id"], "IND")

        # Abandoned match returns winning_team_id=None and is_abandoned=True
        res_ab = evaluate_match_completion(
            {
                "format": "ODI",
                "state": "LIVE_BALL_BY_BALL",
                "team_a_id": "IND",
                "team_b_id": "AUS",
                "team_a_name": "India",
                "team_b_name": "Australia",
                "current_innings": 2,
                "current_score": 80,
                "current_wickets": 2,
                "current_overs": 14.0,
                "match_status_text": "Match abandoned due to rain - No result",
            }
        )
        self.assertTrue(res_ab["is_completed"])
        self.assertTrue(res_ab.get("is_abandoned"))
        self.assertIsNone(res_ab["winning_team_id"])

    def test_self_learning_skips_abandoned_and_preserves_t20_stats_on_odi(self):
        async def _run():
            with tempfile.TemporaryDirectory() as tmpdir:
                db_path = os.path.join(tmpdir, "sl.db")
                orig_path = db_mod.DB_PATH
                db_mod.DB_PATH = db_path
                try:
                    await db_mod.init_db()
                    async with aiosqlite.connect(db_path) as conn:
                        conn.row_factory = aiosqlite.Row
                        await conn.execute(
                            "INSERT OR REPLACE INTO teams (id, name, short_name, color, elo_home, elo_away_subcontinent, elo_away_sena) "
                            "VALUES ('IND', 'India', 'IND', '#1d4ed8', 1600, 1600, 1600), ('AUS', 'Australia', 'AUS', '#eab308', 1600, 1600, 1600)"
                        )
                        await conn.execute(
                            "INSERT INTO players (id, name, team_id, role, t20_batting_avg, t20_batting_sr, t20_economy, intl_balls_faced, intl_balls_bowled) "
                            "VALUES ('p_bat', 'Test Batter', 'IND', 'batter', 40.0, 145.0, 8.0, 500, 0), "
                            "('p_bwl', 'Test Bowler', 'AUS', 'bowler', 15.0, 110.0, 7.5, 0, 500)"
                        )
                        await conn.execute(
                            "INSERT INTO matches (id, series_name, format, team_a_id, team_b_id, venue_id, scheduled_start, state, p_team_a, match_status_text) "
                            "VALUES ('m_ab', 'ODI Series', 'ODI', 'IND', 'AUS', 'v1', '2026-12-01T10:00:00Z', 'COMPLETED', 60.0, 'Match abandoned due to rain - No result')"
                        )
                        # 2. Completed ODI match -> must NOT overwrite t20_batting_sr / t20_economy
                        await conn.execute(
                            "INSERT INTO matches (id, series_name, format, team_a_id, team_b_id, venue_id, scheduled_start, state, p_team_a, match_status_text, current_score, innings_1_score) "
                            "VALUES ('m_odi', 'ODI Series', 'ODI', 'IND', 'AUS', 'v1', '2026-12-01T10:00:00Z', 'COMPLETED', 55.0, 'India won by 20 runs', 250, 270)"
                        )
                        for b in range(1, 7):
                            await conn.execute(
                                "INSERT INTO match_deliveries (match_id, innings, over, ball, striker_id, non_striker_id, bowler_id, runs_batter, extras, is_wicket, score_after, wickets_after, p_team_a_after) "
                                "VALUES ('m_odi', 1, 1, ?, 'p_bat', 'p_bat', 'p_bwl', 0, 0, 0, 0, 0, 55.0)",
                                (b,),
                            )
                        await conn.commit()

                        r_ab = await process_completed_match_learning("m_ab", conn)
                        self.assertEqual(r_ab.get("status"), "skipped_abandoned")

                        r_odi = await process_completed_match_learning("m_odi", conn)
                        self.assertEqual(r_odi.get("status"), "success")

                        async with conn.execute("SELECT t20_batting_sr, intl_balls_faced FROM players WHERE id='p_bat'") as cur:
                            row = await cur.fetchone()
                            self.assertAlmostEqual(row["t20_batting_sr"], 145.0, places=2)
                            self.assertEqual(row["intl_balls_faced"], 506)
                finally:
                    db_mod.DB_PATH = orig_path

        asyncio.run(_run())


class TestBatch3ScrapersAndParsers(unittest.TestCase):
    def test_cricapi_parser_accepts_both_key_styles_and_dls(self):
        ctx = CricApiMatchParser.parse_match_data(
            {
                "id": "cric-1",
                "match_type": "odi",
                "status_text": "India need 45 runs in 30 balls (DLS method)",
                "score": [
                    {"r": 240, "w": 8, "o": 45.0, "inning": "Australia Inning 1"},
                    {"r": 165, "w": 4, "o": 30.0, "inning": "India Inning 1"},
                ],
            }
        )
        self.assertEqual(ctx.format, "ODI")
        self.assertTrue(ctx.is_dls_applied)
        self.assertEqual(ctx.runs_needed, 45)
        self.assertEqual(ctx.balls_remaining, 30)
        self.assertEqual(ctx.revised_target, 210)

    def test_cricdata_parse_score_string_declared(self):
        parsed = CricDataManager.parse_score_string("720/9d (180.4)")
        self.assertEqual(parsed["runs"], 720)
        self.assertEqual(parsed["wickets"], 9)
        self.assertEqual(parsed["overs"], 180)
        self.assertEqual(parsed["balls"], 4)

    def test_failover_scraper_senior_mens_and_4_innings_test(self):
        # ICC World Cup Group A senior men's match must NOT be rejected
        self.assertTrue(
            is_senior_mens_international(
                {
                    "title": "India vs Pakistan, 7th Match, Group A",
                    "series_name": "ICC Men's T20 World Cup 2026",
                    "team_a": "IND",
                    "team_b": "PAK",
                }
            )
        )
        # Women's and U19 must still be rejected
        self.assertFalse(
            is_senior_mens_international(
                {"title": "India Women vs Australia Women", "series_name": "Women's ODI Series"}
            )
        )
        self.assertFalse(
            is_senior_mens_international(
                {"title": "India U19 vs England U19", "series_name": "U19 World Cup"}
            )
        )

        # 4-innings Test telemetry parsing (works with both " v " and " vs ")
        fs = FailoverScraper()
        tel = fs.parse_test_telemetry(
            "IND 350 & 220/6d vs AUS 300 & 145/4 * Day 5: Australia need 126 runs",
            "IND",
            "AUS",
        )
        self.assertIsNotNone(tel)
        self.assertEqual(tel["current_innings"], 4)
        self.assertEqual(len(tel["all_innings"]), 4)
        self.assertEqual(tel["all_innings"][0]["runs"], 350)
        self.assertEqual(tel["all_innings"][1]["runs"], 300)
        self.assertEqual(tel["all_innings"][2]["runs"], 220)
        self.assertEqual(tel["all_innings"][3]["runs"], 145)
        self.assertEqual(tel["active_team"], "AUS")

    def test_cricbuzz_score_components_declared_and_ov_suffix(self):
        api = CricbuzzScoreApi()
        p1 = api.parse_score_components("IND 450/8d (118.4 ov)")
        self.assertEqual((p1["runs"], p1["wickets"], p1["overs"], p1["balls"]), (450, 8, 118, 4))
        p2 = api.parse_score_components("AUS 310 all out (98.2)")
        self.assertEqual((p2["runs"], p2["wickets"], p2["overs"], p2["balls"]), (310, 10, 98, 2))


class TestProductionReadinessFixes(unittest.TestCase):
    def test_piml_engine_loads_native_boosters_without_sklearn(self):
        import sys
        from unittest import mock
        import xgboost as xgb
        from backend.engine.piml_engine import CricketPIMLEngine

        eng = CricketPIMLEngine()
        # Simulate Render production environment where scikit-learn is absent
        with mock.patch.dict(sys.modules, {"sklearn": None}):
            eng.train_or_load_models(force_retrain=False)
            for fmt in ("TEST", "ODI", "T20"):
                self.assertIn(fmt, eng.regressors)
                self.assertIn(fmt, eng.classifiers)
                self.assertIsInstance(eng.regressors[fmt], xgb.Booster)
                self.assertIsInstance(eng.classifiers[fmt], xgb.Booster)
            res = eng.predict_piml(
                score=120, overs=22.0, wickets=2, fmt="ODI",
                pitch_archetype="balanced", team_a="SA", team_b="BAN",
            )
            self.assertGreaterEqual(res["proj_final"], 120)
            self.assertAlmostEqual(res["prob_a"] + res["prob_b"], 100.0, delta=0.2)

    def test_frontend_worker_canonical_url_www_redirect_and_api_head(self):
        from pathlib import Path
        repo_root = Path(__file__).resolve().parents[2]
        wrangler_txt = (repo_root / "frontend" / "wrangler.jsonc").read_text(encoding="utf-8")
        self.assertIn('"NEXT_PUBLIC_SITE_URL": "https://cricoracle.site"', wrangler_txt)
        self.assertNotIn('"NEXT_PUBLIC_SITE_URL": "https://www.cricoracle.site"', wrangler_txt)

        worker_txt = (repo_root / "frontend" / "worker.mjs").read_text(encoding="utf-8")
        self.assertIn("www.cricoracle.site", worker_txt)
        self.assertIn("Response.redirect", worker_txt)

        route_txt = (repo_root / "frontend" / "app" / "api" / "[...path]" / "route.ts").read_text(encoding="utf-8")
        self.assertIn("export async function HEAD(", route_txt)

    def test_stage4_innings1_end_of_innings_continuity_odi_and_t20i(self):
        from backend.engine.stage4_live import calculate_stage4_live, run_live_vectorized_monte_carlo

        bat = {"id": "b1", "name": "Mustafizur Rahman", "role": "Bowler", "balls_faced": 5}
        ns = {"id": "b2", "name": "Taskin Ahmed", "role": "Bowler", "balls_faced": 8}
        bowl = {"id": "bw1", "name": "Kagiso Rabada", "role": "Bowler", "bowling_style": "Right-arm fast"}

        # 1. SA vs BAN ODI 49.5 -> 50.0 across pitches (stateless + step, +1/+4/+6/WKT)
        for pitch, venue in (("balanced", "east_london"), ("green", "johannesburg"), ("dusty", "east_london")):
            mc_495, _, _ = run_live_vectorized_monte_carlo(
                innings=1, current_score=270, current_wickets=9, current_overs=49, current_balls=5,
                target_runs=None, p0_pre_match=24.0, team_a_batting=True, team_a="BAN", team_b="SA",
                match_format="ODI", live_pitch_type=pitch, venue_name=venue, is_day_night=True,
            )
            mc_500_1, _, _ = run_live_vectorized_monte_carlo(
                innings=1, current_score=271, current_wickets=9, current_overs=50, current_balls=0,
                target_runs=None, p0_pre_match=24.0, team_a_batting=True, team_a="BAN", team_b="SA",
                match_format="ODI", live_pitch_type=pitch, venue_name=venue, is_day_night=True,
            )
            mc_500_4, _, _ = run_live_vectorized_monte_carlo(
                innings=1, current_score=274, current_wickets=9, current_overs=50, current_balls=0,
                target_runs=None, p0_pre_match=24.0, team_a_batting=True, team_a="BAN", team_b="SA",
                match_format="ODI", live_pitch_type=pitch, venue_name=venue, is_day_night=True,
            )
            mc_500_wkt, _, _ = run_live_vectorized_monte_carlo(
                innings=1, current_score=270, current_wickets=10, current_overs=50, current_balls=0,
                target_runs=None, p0_pre_match=24.0, team_a_batting=True, team_a="BAN", team_b="SA",
                match_format="ODI", live_pitch_type=pitch, venue_name=venue, is_day_night=True,
            )
            self.assertLessEqual(abs(mc_500_1 - mc_495), 2.0, f"{pitch}: 49.5->50.0 (+1) cliff: {mc_495}->{mc_500_1}")
            self.assertLessEqual(abs(mc_500_4 - mc_495), 3.5, f"{pitch}: 49.5->50.0 (+4) cliff: {mc_495}->{mc_500_4}")
            # A wicket on 49.5 (0 runs added) must never increase batting team's win probability
            self.assertLessEqual(mc_500_wkt, mc_495 + 0.2, f"{pitch}: 49.5->50.0 (WKT) rose: {mc_495}->{mc_500_wkt}")

            r_495 = calculate_stage4_live(
                innings=1, score=270, wickets=9, overs=49, balls=5, target=None,
                striker=bat, non_striker=ns, bowler=bowl, team_a_batting=True,
                p0_pre_match=24.0, previous_p_team_a=mc_495, dugout_players=[], bowlers_list=[bowl],
                team_a="BAN", team_b="SA", match_format="ODI", live_pitch_type=pitch, venue_name=venue,
                is_day_night=True,
            )
            r_500 = calculate_stage4_live(
                innings=1, score=271, wickets=9, overs=50, balls=0, target=None,
                striker=bat, non_striker=ns, bowler=bowl, team_a_batting=True,
                p0_pre_match=24.0, previous_p_team_a=r_495["p_team_a"], dugout_players=[], bowlers_list=[bowl],
                team_a="BAN", team_b="SA", match_format="ODI", live_pitch_type=pitch, venue_name=venue,
                is_day_night=True, prev_innings=1, prev_score=270, prev_wickets=9, prev_overs=49, prev_balls=5,
            )
            self.assertLessEqual(abs(r_500["p_team_a"] - r_495["p_team_a"]), 2.0)
            self.assertLessEqual(abs(r_500["raw_p_team_a"] - r_495["raw_p_team_a"]), 2.0)
            self.assertLessEqual(abs(r_500["wpa"]), 2.0)

        # 2. Early ODI all-out (42.2 220/9 -> 42.3 220/10) must drop (not jump up) batting prob
        r_422 = calculate_stage4_live(
            innings=1, score=220, wickets=9, overs=42, balls=2, target=None,
            striker=bat, non_striker=ns, bowler=bowl, team_a_batting=True,
            p0_pre_match=24.0, previous_p_team_a=20.0, dugout_players=[], bowlers_list=[bowl],
            team_a="BAN", team_b="SA", match_format="ODI", live_pitch_type="balanced", venue_name="east_london",
        )
        r_423_out = calculate_stage4_live(
            innings=1, score=220, wickets=10, overs=42, balls=3, target=None,
            striker=bat, non_striker=ns, bowler=bowl, team_a_batting=True,
            p0_pre_match=24.0, previous_p_team_a=r_422["p_team_a"], dugout_players=[], bowlers_list=[bowl],
            team_a="BAN", team_b="SA", match_format="ODI", live_pitch_type="balanced", venue_name="east_london",
            prev_innings=1, prev_score=220, prev_wickets=9, prev_overs=42, prev_balls=2,
        )
        self.assertLess(r_423_out["p_team_a"], r_422["p_team_a"])
        self.assertLessEqual(abs(r_423_out["p_team_a"] - r_422["p_team_a"]), 8.0)

        # 3. T20I 19.5 -> 20.0 and curtailed ODI 35.5 -> 36.0 continuity
        t20_195, _, _ = run_live_vectorized_monte_carlo(
            innings=1, current_score=174, current_wickets=8, current_overs=19, current_balls=5,
            target_runs=None, p0_pre_match=28.0, team_a_batting=True, team_a="SL", team_b="IND",
            match_format="T20I", live_pitch_type="flat", venue_name="mumbai",
        )
        t20_200, _, _ = run_live_vectorized_monte_carlo(
            innings=1, current_score=175, current_wickets=8, current_overs=20, current_balls=0,
            target_runs=None, p0_pre_match=28.0, team_a_batting=True, team_a="SL", team_b="IND",
            match_format="T20I", live_pitch_type="flat", venue_name="mumbai",
        )
        self.assertLessEqual(abs(t20_200 - t20_195), 2.5)

        curt_355, _, _ = run_live_vectorized_monte_carlo(
            innings=1, current_score=216, current_wickets=7, current_overs=35, current_balls=5,
            target_runs=None, p0_pre_match=24.0, team_a_batting=True, team_a="BAN", team_b="SA",
            match_format="ODI", live_pitch_type="balanced", venue_name="east_london", scheduled_overs=36.0,
        )
        curt_360, _, _ = run_live_vectorized_monte_carlo(
            innings=1, current_score=217, current_wickets=7, current_overs=36, current_balls=0,
            target_runs=None, p0_pre_match=24.0, team_a_batting=True, team_a="BAN", team_b="SA",
            match_format="ODI", live_pitch_type="balanced", venue_name="east_london", scheduled_overs=36.0,
        )
        self.assertLessEqual(abs(curt_360 - curt_355), 2.5)

    def test_completed_match_6_hour_retention_db_and_api(self):
        import asyncio
        import tempfile
        from datetime import datetime, timedelta, timezone
        from pathlib import Path
        from unittest import mock
        import aiosqlite
        from backend.database.db import (
            COMPLETED_MATCH_RETENTION_HOURS,
            SCHEMA_PATH,
            is_completed_match_within_retention,
            purge_expired_completed_matches,
        )

        self.assertEqual(COMPLETED_MATCH_RETENTION_HOURS, 6.0)
        now_utc = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)

        # 1. Pure retention boundary helper tests
        self.assertTrue(
            is_completed_match_within_retention(
                {"completed_at": (now_utc - timedelta(hours=1)).isoformat()}, now_utc=now_utc
            )
        )
        self.assertTrue(
            is_completed_match_within_retention(
                {"completed_at": (now_utc - timedelta(hours=5, minutes=59)).isoformat()}, now_utc=now_utc
            )
        )
        self.assertFalse(
            is_completed_match_within_retention(
                {"completed_at": (now_utc - timedelta(hours=6, minutes=5)).isoformat()}, now_utc=now_utc
            )
        )
        self.assertFalse(is_completed_match_within_retention({"completed_at": None}, now_utc=now_utc))
        self.assertFalse(is_completed_match_within_retention({"completed_at": "invalid-ts"}, now_utc=now_utc))

        # 2. SQLite purge + GET /api/matches integration test on isolated temp DB
        async def _run_async_checks():
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_db = Path(tmpdir) / "test_retention.db"
                orig_path = db_mod.DB_PATH
                db_mod.DB_PATH = tmp_db

                async def _open_tmp_db():
                    c = await aiosqlite.connect(str(tmp_db))
                    c.row_factory = aiosqlite.Row
                    await c.execute("PRAGMA foreign_keys = ON;")
                    return c

                conn = None
                try:
                    await db_mod.init_db()
                    conn = await _open_tmp_db()
                    await conn.execute(
                        "CREATE TABLE IF NOT EXISTS facebook_publish_log ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL, event_type TEXT NOT NULL, message TEXT)"
                    )
                    await conn.execute(
                        "INSERT INTO teams (id, name, short_name, color) VALUES ('SA', 'South Africa', 'SA', '#16a34a')"
                    )
                    await conn.execute(
                        "INSERT INTO teams (id, name, short_name, color) VALUES ('BAN', 'Bangladesh', 'BAN', '#047857')"
                    )
                    await conn.execute(
                        "INSERT INTO venues (id, name, city, country, region_cluster, pitch_type) "
                        "VALUES ('east_london', 'Buffalo Park', 'East London', 'South Africa', 'sena', 'balanced')"
                    )
                    await conn.execute(
                        "INSERT INTO players (id, name, team_id, role) VALUES ('p_test_1', 'Temba Bavuma', 'SA', 'batter')"
                    )

                    live_now = datetime.now(timezone.utc)
                    recent_iso = (live_now - timedelta(hours=2)).isoformat()
                    expired_iso = (live_now - timedelta(hours=7)).isoformat()
                    sched_iso = (live_now - timedelta(hours=4)).isoformat()

                    rows = [
                        (
                            "m_live_test", "SA vs BAN 3rd ODI", "ODI", "SA", "BAN", "east_london",
                            sched_iso, "LIVE_BALL_BY_BALL", None, 150, 2, 25, 0,
                            62.0, 38.0, "SA 150/2 (25.0 ov)", "SA 150/2 (25.0 ov)",
                        ),
                        (
                            "m_recent_done", "SA vs BAN 2nd ODI", "ODI", "SA", "BAN", "east_london",
                            sched_iso, "COMPLETED", recent_iso, 357, 6, 50, 0,
                            100.0, 0.0, "South Africa won by 80 runs", "South Africa won by 80 runs",
                        ),
                        (
                            "m_expired_done", "SA vs BAN 1st ODI", "ODI", "SA", "BAN", "east_london",
                            (live_now - timedelta(hours=12)).isoformat(), "COMPLETED", expired_iso, 280, 10, 48, 0,
                            100.0, 0.0, "South Africa won by 40 runs", "South Africa won by 40 runs",
                        ),
                        (
                            "m_legacy_done", "SA vs BAN Warmup ODI", "ODI", "SA", "BAN", "east_london",
                            (live_now - timedelta(hours=12)).isoformat(), "COMPLETED", None, 250, 10, 45, 0,
                            100.0, 0.0, "South Africa won by 10 runs", "South Africa won by 10 runs",
                        ),
                        (
                            "m_replay_old", "Replay Fixture", "T20I", "SA", "BAN", "east_london",
                            sched_iso, "LIVE_BALL_BY_BALL", None, 10, 0, 1, 0,
                            50.0, 50.0, "Live", "Live",
                        ),
                    ]
                    for r in rows:
                        await conn.execute(
                            """
                            INSERT INTO matches (
                                id, series_name, format, team_a_id, team_b_id, venue_id,
                                scheduled_start, state, completed_at, current_score, current_wickets,
                                current_overs, current_balls, p_team_a, p_team_b,
                                match_status_text, last_event_description
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            r,
                        )
                    for mid in ("m_recent_done", "m_expired_done"):
                        await conn.execute(
                            "INSERT INTO match_squads (match_id, team_id, player_id, is_confirmed_xi, batting_order) VALUES (?, 'SA', 'p_test_1', 1, 1)",
                            (mid,),
                        )
                        await conn.execute(
                            "INSERT INTO facebook_publish_log (match_id, event_type, message) VALUES (?, 'MATCH_RESULT', 'Posted')",
                            (mid,),
                        )
                    await conn.execute(
                        "INSERT INTO facebook_publish_log (match_id, event_type, message) VALUES ('m_replay_old', 'PRE_MATCH', 'Replay')"
                    )
                    await conn.commit()

                    # API should include LIVE + recent COMPLETED (<6h) and exclude expired/legacy COMPLETED even before purge
                    import backend.main as main_mod
                    main_mod.invalidate_match_response_cache(None)
                    try:
                        with mock.patch.object(main_mod, "get_db", side_effect=_open_tmp_db):
                            public_list = await main_mod.get_matches(state=None, x_admin_auth=None, authorization=None)
                    finally:
                        main_mod.invalidate_match_response_cache(None)

                    returned_ids = {m["id"]: m for m in public_list}
                    self.assertIn("m_live_test", returned_ids)
                    self.assertIn("m_recent_done", returned_ids)
                    self.assertNotIn("m_expired_done", returned_ids)
                    self.assertNotIn("m_legacy_done", returned_ids)
                    self.assertEqual(returned_ids["m_recent_done"]["state"], "COMPLETED")
                    self.assertTrue(returned_ids["m_recent_done"]["is_completed"])
                    self.assertIn("South Africa won by 80 runs", returned_ids["m_recent_done"]["last_event_description"])

                    # Purge should remove expired, legacy, and replay rows while preserving recent (<6h) and live matches
                    purged = await purge_expired_completed_matches(conn, now_utc=live_now)
                    await conn.commit()
                    self.assertIn("m_expired_done", purged)
                    self.assertIn("m_legacy_done", purged)
                    self.assertIn("m_replay_old", purged)
                    self.assertNotIn("m_recent_done", purged)
                    self.assertNotIn("m_live_test", purged)

                    async with conn.execute("SELECT id FROM matches") as cur:
                        remaining = {row["id"] for row in await cur.fetchall()}
                    self.assertEqual(remaining, {"m_live_test", "m_recent_done"})

                    async with conn.execute("SELECT match_id FROM match_squads") as cur:
                        remaining_sq = {row["match_id"] for row in await cur.fetchall()}
                    self.assertEqual(remaining_sq, {"m_recent_done"})

                    async with conn.execute("SELECT match_id FROM facebook_publish_log") as cur:
                        remaining_fb = {row["match_id"] for row in await cur.fetchall()}
                    self.assertEqual(remaining_fb, {"m_recent_done", "m_expired_done"})
                finally:
                    if conn is not None:
                        await conn.close()
                    db_mod.DB_PATH = orig_path

        asyncio.run(_run_async_checks())

        # 3. Frontend surfaces recently finished matches + completed_at type
        repo_root = Path(__file__).resolve().parents[2]
        page_txt = (repo_root / "frontend" / "app" / "page.tsx").read_text(encoding="utf-8")
        self.assertIn("Recently Finished Matches", page_txt)
        self.assertIn("filteredCompletedMatches", page_txt)
        card_txt = (repo_root / "frontend" / "components" / "MatchCard.tsx").read_text(encoding="utf-8")
        self.assertIn("completed_at?: string | null;", card_txt)

    def test_weekly_retrain_workflow_uses_node24_actions(self):
        from pathlib import Path
        repo_root = Path(__file__).resolve().parents[2]
        wf_txt = (repo_root / ".github" / "workflows" / "weekly_retrain.yml").read_text(encoding="utf-8")
        self.assertIn("actions/checkout@v7", wf_txt)
        self.assertIn("actions/setup-python@v7", wf_txt)
        self.assertIn("actions/cache@v6", wf_txt)
        self.assertNotIn("actions/checkout@v4", wf_txt)
        self.assertNotIn("actions/setup-python@v5", wf_txt)
        self.assertNotIn("actions/cache@v4", wf_txt)

    def test_stage3_pretoss_symmetry_and_zero_drift_on_opt_to_bowl(self):
        from backend.engine.stage3_xi_locked import calculate_stage3_xi_locked
        from backend.engine.stage3_ground_pitch_model import compute_stage3_dual_first_innings_projections

        xi_sa = [
            {"id": f"sa_{i}", "name": f"SA Player {i}", "role": "batter" if i <= 6 else "bowler", "batting_order": i}
            for i in range(1, 12)
        ]
        xi_ban = [
            {"id": f"ban_{i}", "name": f"BAN Player {i}", "role": "batter" if i <= 6 else "bowler", "batting_order": i}
            for i in range(1, 12)
        ]
        venue = {"id": "centurion", "name": "SuperSport Park", "city": "Centurion", "country": "South Africa", "dew_factor": 0.35}

        # Pre-toss must be strictly symmetric across team ordering and match dual calibrated p0 exactly
        res_ab = calculate_stage3_xi_locked(
            confirmed_xi_a=xi_sa, confirmed_xi_b=xi_ban,
            toss_winner_id="", toss_decision="",
            venue=venue, team_a_id="SA", team_b_id="BAN", match_format="T20I",
        )
        res_ba = calculate_stage3_xi_locked(
            confirmed_xi_a=xi_ban, confirmed_xi_b=xi_sa,
            toss_winner_id="", toss_decision="",
            venue=venue, team_a_id="BAN", team_b_id="SA", match_format="T20I",
        )
        dual_ab = compute_stage3_dual_first_innings_projections(
            fmt="T20I", team_a_id="SA", team_b_id="BAN",
            xi_a=xi_sa, xi_b=xi_ban, venue_name=venue["name"], city=venue["city"], venue_id=venue["id"],
        )
        self.assertEqual(res_ab["cricsheet_toss_edge_pct"], 0.0)
        self.assertAlmostEqual(res_ab["p_team_a"], dual_ab["p0_team_a"], places=1)
        self.assertAlmostEqual(res_ab["p_team_a"] + res_ba["p_team_a"], 100.0, delta=0.2)

        # Opt to bowl: deterministic across repeated calls (no continuous fluctuation)
        res_toss_1 = calculate_stage3_xi_locked(
            confirmed_xi_a=xi_sa, confirmed_xi_b=xi_ban,
            toss_winner_id="SA", toss_decision="bowl",
            venue=venue, team_a_id="SA", team_b_id="BAN", match_format="T20I",
        )
        res_toss_2 = calculate_stage3_xi_locked(
            confirmed_xi_a=xi_sa, confirmed_xi_b=xi_ban,
            toss_winner_id="SA", toss_decision="bowl",
            venue=venue, team_a_id="SA", team_b_id="BAN", match_format="T20I",
        )
        self.assertEqual(res_toss_1["p_team_a"], res_toss_2["p_team_a"])
        self.assertEqual(res_toss_1["p_team_b"], res_toss_2["p_team_b"])

    def test_resource_tank_at_9_wickets_down_realistic_ceiling(self):
        from backend.engine.stage4_live import evaluate_quality_resource_tanks

        # Case 1: 9 wickets down with 1 recognized batter (#5) stranded with #11 — must never report 21%
        squad_one_rec = [
            {"id": f"aus_{i}", "name": f"AUS {i}", "role": "top_order_batter" if i <= 7 else "frontline_pacer",
             "is_confirmed_xi": 1, "batting_order": i,
             "is_out": 0 if i in (5, 11) else 1,
             "dismissal": "batting" if i in (5, 11) else "c Latham b Henry",
             "bat_score": 78.0 if i <= 6 else 22.0, "overall_avg": 52.0 if i <= 6 else 10.0}
            for i in range(1, 12)
        ]
        res_one_rec = evaluate_quality_resource_tanks(
            wickets=9, dugout_players=squad_one_rec, bowlers=[], overs_bowled=82.0,
            match_format="TEST", live_pitch_type="balanced", current_innings=1,
        )
        self.assertEqual(res_one_rec["recognized_batters_left"], 1)
        self.assertLessEqual(res_one_rec["batting_tank_pct"], 11.0)
        self.assertGreater(res_one_rec["batting_tank_pct"], 1.0)

        # Case 2: 9 wickets down with partial dismissal flags + stale balls_faced on top-order batters
        squad_unflagged = [
            {"id": f"aus_{i}", "name": f"AUS {i}", "role": "top_order_batter" if i <= 7 else "frontline_pacer",
             "is_confirmed_xi": 1, "batting_order": i,
             "is_out": 1 if i in (1, 2, 3) else 0,
             "dismissal": "batting" if i in (10, 11) else ("b Henry" if i <= 3 else ""),
             "balls_faced": 45 if i <= 7 else 10,
             "bat_score": 75.0 if i <= 6 else 20.0}
            for i in range(1, 12)
        ]
        res_tail = evaluate_quality_resource_tanks(
            wickets=9, dugout_players=squad_unflagged, bowlers=[], overs_bowled=82.0,
            match_format="TEST", live_pitch_type="balanced", current_innings=1,
        )
        self.assertEqual(res_tail["recognized_batters_left"], 0)
        self.assertLessEqual(res_tail["batting_tank_pct"], 6.0)

    def test_ongoing_test_match_not_falsely_completed_on_feed_gap_and_self_heals(self):
        import asyncio
        import tempfile
        from datetime import datetime, timedelta, timezone
        from pathlib import Path
        from unittest.mock import patch
        import aiosqlite
        from backend.scraper.providers.cricapi_provider import CricApiSquadProvider

        class _MockResp:
            def __init__(self, payload):
                self.status_code = 200
                self._payload = payload
            def json(self):
                return self._payload

        class _MockClient:
            def __init__(self, payload):
                self._payload = payload
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def get(self, *a, **kw):
                return _MockResp(self._payload)

        async def _scenario():
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_db = Path(tmpdir) / "aus_nz_test.db"
                orig_path = db_mod.DB_PATH
                db_mod.DB_PATH = tmp_db
                conn = None
                try:
                    await db_mod.init_db()
                    conn = await aiosqlite.connect(str(tmp_db))
                    conn.row_factory = aiosqlite.Row
                    await conn.execute(
                        "INSERT INTO teams (id, name, short_name, color) VALUES "
                        "('AUS', 'Australia', 'AUS', '#eab308'), ('NZ', 'New Zealand', 'NZ', '#111827')"
                    )
                    await conn.execute(
                        "INSERT INTO venues (id, name, city, country, region_cluster, pitch_type) "
                        "VALUES ('perth', 'Perth Stadium', 'Perth', 'Australia', 'sena', 'bouncy')"
                    )
                    sched_2d_ago = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
                    mid = "m_cricapi_aus_nz_1111222233334444"
                    await conn.execute(
                        """
                        INSERT INTO matches (
                            id, series_name, format, team_a_id, team_b_id, venue_id,
                            scheduled_start, state, current_innings, current_score, current_wickets,
                            current_overs, current_balls, innings_1_team_id, innings_1_score,
                            p_team_a, p_team_b, p_draw, match_status_text
                        ) VALUES (
                            ?, 'New Zealand tour of Australia 2026 - 1st Test', 'TEST', 'AUS', 'NZ', 'perth',
                            ?, 'LIVE_BALL_BY_BALL', 1, 295, 9, 86, 2, 'AUS', 295,
                            55.0, 32.0, 13.0, 'Day 2: Stumps - Australia 295/9'
                        )
                        """,
                        (mid, sched_2d_ago),
                    )
                    await conn.commit()

                    provider = CricApiSquadProvider(api_key="paid-key-test", fallback_key="free-key")
                    empty_payload = {"status": "success", "info": {"hitsToday": 10, "hitsLimit": 2000}, "data": []}

                    # Even after 15 consecutive empty polls (e.g. overnight Stumps), Test must stay LIVE
                    with patch(
                        "backend.scraper.providers.cricapi_provider.httpx.Client",
                        side_effect=lambda *a, **kw: _MockClient(empty_payload),
                    ):
                        for _ in range(15):
                            provider._cached_live_scores_time = 0.0
                            await provider.sync_live_senior_mens_matches(conn)

                    async with conn.execute("SELECT state FROM matches WHERE id = ?", (mid,)) as cur:
                        st_after_gap = (await cur.fetchone())[0]
                    self.assertEqual(st_after_gap, "LIVE_BALL_BY_BALL")

                    # Now simulate a previously falsely-COMPLETED Test (without official result phrase)
                    await conn.execute(
                        "UPDATE matches SET state = 'COMPLETED', completed_at = ? WHERE id = ?",
                        (datetime.now(timezone.utc).isoformat(), mid),
                    )
                    await conn.commit()

                    live_resume_payload = {
                        "status": "success",
                        "info": {"hitsToday": 11, "hitsLimit": 2000},
                        "data": [
                            {
                                "id": "1111222233334444-abcd",
                                "series": "New Zealand tour of Australia 2026 - 1st Test",
                                "matchType": "test",
                                "ms": "live",
                                "status": "Day 3: Session 1 - Australia lead by 142 runs",
                                "dateTimeGMT": sched_2d_ago,
                                "t1": "Australia [AUS]",
                                "t2": "New Zealand [NZ]",
                                "t1s": "312/10 (91.4)",
                                "t2s": "170/4 (52.0)",
                            }
                        ],
                    }
                    with patch(
                        "backend.scraper.providers.cricapi_provider.ENABLE_TEST_MATCH_PREDICTIONS",
                        True,
                    ), patch(
                        "backend.scraper.providers.cricapi_provider.httpx.Client",
                        side_effect=lambda *a, **kw: _MockClient(live_resume_payload),
                    ):
                        provider._cached_live_scores_time = 0.0
                        await provider.sync_live_senior_mens_matches(conn)

                    async with conn.execute("SELECT state, completed_at FROM matches WHERE id = ?", (mid,)) as cur:
                        reopened = await cur.fetchone()
                    self.assertEqual(reopened["state"], "LIVE_BALL_BY_BALL")
                    self.assertIsNone(reopened["completed_at"])
                finally:
                    if conn is not None:
                        await conn.close()
                    db_mod.DB_PATH = orig_path

        asyncio.run(_scenario())

    def test_venue_resolution_host_inference_and_adelaide_healing(self):
        import asyncio
        import tempfile
        from datetime import datetime, timedelta, timezone
        from pathlib import Path
        from unittest.mock import patch
        import aiosqlite
        from backend.scraper.providers.cricapi_provider import CricApiSquadProvider

        # 1. Host country inference from series naming
        self.assertEqual(
            CricApiSquadProvider.infer_host_country_from_series("New Zealand tour of Australia 2026 - 2nd Test"),
            "AUS",
        )
        self.assertEqual(
            CricApiSquadProvider.infer_host_country_from_series("Bangladesh tour of South Africa 2026"),
            "SA",
        )
        self.assertEqual(
            CricApiSquadProvider.infer_host_country_from_series("India in England 2026"),
            "ENG",
        )

        class _MockResp:
            def __init__(self, payload):
                self.status_code = 200
                self._payload = payload
            def json(self):
                return self._payload

        class _MockClient:
            def __init__(self, payload):
                self._payload = payload
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def get(self, *a, **kw):
                return _MockResp(self._payload)

        async def _scenario():
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_db = Path(tmpdir) / "venue_heal.db"
                orig_path = db_mod.DB_PATH
                db_mod.DB_PATH = tmp_db
                conn = None
                try:
                    await db_mod.init_db()
                    conn = await aiosqlite.connect(str(tmp_db))
                    conn.row_factory = aiosqlite.Row
                    await conn.execute(
                        "INSERT INTO teams (id, name, short_name, color) VALUES "
                        "('NZ', 'New Zealand', 'NZ', '#111827'), ('AUS', 'Australia', 'AUS', '#eab308')"
                    )
                    await conn.execute(
                        "INSERT INTO venues (id, name, city, country, region_cluster, pitch_type) VALUES "
                        "('wellington', 'Sky Stadium', 'Wellington', 'New Zealand', 'sena', 'green'), "
                        "('mcg', 'Melbourne Cricket Ground', 'Melbourne', 'Australia', 'sena', 'bouncy')"
                    )
                    await conn.commit()

                    provider = CricApiSquadProvider(api_key="paid-key-venue", fallback_key="free-key")

                    # 2. Brand-new NZ vs AUS match ("tour of Australia") without match_info venue must NOT default to Wellington
                    new_row = await provider._ensure_and_insert_live_match(
                        conn,
                        {
                            "series_name": "New Zealand tour of Australia 2026 - 2nd Test",
                            "team_a_name": "New Zealand",
                            "team_b_name": "Australia",
                            "date_time_gmt": datetime.now(timezone.utc).isoformat(),
                            "status_text": "Day 1: Session 1",
                        },
                        "NZ", "AUS", "TEST", "m_cricapi_nz_aus_noinfo_test",
                    )
                    self.assertIsNotNone(new_row)
                    self.assertEqual(new_row["venue_id"], "mcg")
                    self.assertNotEqual(new_row["venue_id"], "wellington")

                    # 3. Existing live NZ vs AUS match wrongly stuck on 'wellington' heals to 'adelaide' from match_info
                    real_uuid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
                    mid_heal = f"m_cricapi_nz_aus_{real_uuid[:16]}"
                    sched_now = (datetime.now(timezone.utc) - timedelta(hours=4)).isoformat()
                    await conn.execute(
                        """
                        INSERT INTO matches (
                            id, series_name, format, team_a_id, team_b_id, venue_id,
                            scheduled_start, state, current_innings, current_score, current_wickets,
                            current_overs, current_balls, p_team_a, p_team_b, p_draw,
                            match_status_text, par_score_projected, batting_tank_pct
                        ) VALUES (
                            ?, 'New Zealand tour of Australia 2026 - 2nd Test', 'TEST', 'NZ', 'AUS', 'wellington',
                            ?, 'LIVE_BALL_BY_BALL', 1, 210, 4, 65, 0, 38.0, 48.0, 14.0,
                            'Day 1: Stumps - Australia 210/4', 340, 52.0
                        )
                        """,
                        (mid_heal, sched_now),
                    )
                    await conn.commit()

                    live_payload = {
                        "status": "success",
                        "info": {"hitsToday": 15, "hitsLimit": 2000},
                        "data": [
                            {
                                "id": real_uuid,
                                "series": "New Zealand tour of Australia 2026 - 2nd Test",
                                "matchType": "test",
                                "ms": "live",
                                "status": "Day 1: Stumps - Australia 210/4",
                                "dateTimeGMT": sched_now,
                                "t1": "New Zealand [NZ]",
                                "t2": "Australia [AUS]",
                                "t1s": "",
                                "t2s": "210/4 (65.0)",
                            }
                        ],
                    }
                    adelaide_info = {
                        "status": "success",
                        "cricapi_match_id": real_uuid,
                        "match_name": "Australia vs New Zealand, 2nd Test",
                        "match_type": "test",
                        "venue_name": "Adelaide Oval, Adelaide",
                        "venue_id": "adelaide",
                        "toss_winner": "Australia",
                        "toss_choice": "bat",
                    }
                    with patch(
                        "backend.scraper.providers.cricapi_provider.ENABLE_TEST_MATCH_PREDICTIONS",
                        True,
                    ), patch(
                        "backend.scraper.providers.cricapi_provider.httpx.Client",
                        side_effect=lambda *a, **kw: _MockClient(live_payload),
                    ), patch.object(
                        provider, "fetch_match_toss_and_venue", return_value=adelaide_info
                    ):
                        provider._cached_live_scores_time = 0.0
                        await provider.sync_live_senior_mens_matches(conn)

                    async with conn.execute("SELECT venue_id FROM matches WHERE id = ?", (mid_heal,)) as cur:
                        healed_vid = (await cur.fetchone())[0]
                    self.assertEqual(healed_vid, "adelaide")

                    async with conn.execute("SELECT id, name, country FROM venues WHERE id = 'adelaide'") as cur:
                        v_row = await cur.fetchone()
                    self.assertIsNotNone(v_row)
                    self.assertEqual(v_row["country"], "Australia")
                finally:
                    if conn is not None:
                        await conn.close()
                    db_mod.DB_PATH = orig_path

        asyncio.run(_scenario())

    def test_poisoned_innings1_carryover_heals_chase_score_and_target(self):
        """Reproduces IND vs SL ODI where current_score stayed stuck at SL's 311/5 while IND was 223/1 (need 89)."""
        import asyncio
        import tempfile
        from datetime import datetime, timedelta, timezone
        from pathlib import Path
        from unittest.mock import patch
        import aiosqlite
        from backend.main import _reconcile_live_innings_score
        from backend.scraper.providers.cricapi_provider import CricApiSquadProvider

        # 1. Read-time self-healing immediately fixes poisoned DB row
        poisoned_row = {
            "state": "LIVE_BALL_BY_BALL",
            "format": "ODI",
            "current_innings": 2,
            "current_score": 311,
            "current_wickets": 5,
            "current_overs": 33,
            "current_balls": 0,
            "innings_1_team_id": "SL",
            "innings_1_score": 311,
            "innings_1_wickets": 5,
            "innings_1_overs": 50.0,
            "innings_2_team_id": "IND",
            "innings_2_score": 223,
            "innings_2_wickets": 1,
            "innings_2_overs": 33.0,
            "target_runs": 400,
            "match_status_text": "India need 89 runs",
        }
        _reconcile_live_innings_score(poisoned_row)
        self.assertEqual(poisoned_row["current_score"], 223)
        self.assertEqual(poisoned_row["current_wickets"], 1)
        self.assertEqual(poisoned_row["target_runs"], 312)
        self.assertEqual(poisoned_row["match_status_text"], "India need 89 runs")

        # 1b. Stale "India need 100 runs" when India is 238/1 (36.0 ov) chasing 312 must reconcile to 74 runs
        stale_status_row = {
            "state": "LIVE_BALL_BY_BALL",
            "format": "ODI",
            "current_innings": 2,
            "current_score": 238,
            "current_wickets": 1,
            "current_overs": 36,
            "current_balls": 0,
            "innings_1_score": 311,
            "innings_2_score": 238,
            "target_runs": 312,
            "match_status_text": "India need 100 runs in 100 balls",
        }
        _reconcile_live_innings_score(stale_status_row)
        self.assertEqual(stale_status_row["match_status_text"], "India need 74 runs in 84 balls")

        # 2. CricAPI sync must NOT skip updating a poisoned row (223 < 311) and must set target=312
        class _MockResp:
            def __init__(self, payload):
                self.status_code = 200
                self._payload = payload
            def json(self):
                return self._payload

        class _MockClient:
            def __init__(self, payload):
                self._payload = payload
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def get(self, *a, **kw):
                return _MockResp(self._payload)

        async def _scenario():
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_db = Path(tmpdir) / "ind_sl_chase.db"
                orig_path = db_mod.DB_PATH
                db_mod.DB_PATH = tmp_db
                conn = None
                try:
                    await db_mod.init_db()
                    conn = await aiosqlite.connect(str(tmp_db))
                    conn.row_factory = aiosqlite.Row
                    await conn.execute(
                        "INSERT INTO teams (id, name, short_name, color) VALUES "
                        "('IND', 'India', 'IND', '#0284c7'), ('SL', 'Sri Lanka', 'SL', '#1d4ed8')"
                    )
                    await conn.execute(
                        "INSERT INTO venues (id, name, city, country, region_cluster, pitch_type) "
                        "VALUES ('wankhede', 'Wankhede Stadium', 'Mumbai', 'India', 'subcontinent', 'flat')"
                    )
                    cid = "03a16c03-ea25-4b11-9999-111122223333"
                    mid = f"m_cricapi_ind_sl_{cid[:16]}"
                    sched = (datetime.now(timezone.utc) - timedelta(hours=5)).isoformat()
                    await conn.execute(
                        """
                        INSERT INTO matches (
                            id, series_name, format, team_a_id, team_b_id, venue_id,
                            scheduled_start, state, current_innings, current_score, current_wickets,
                            current_overs, current_balls, target_runs,
                            innings_1_team_id, innings_1_score, innings_1_wickets, innings_1_overs,
                            innings_2_team_id, innings_2_score, innings_2_wickets, innings_2_overs,
                            p_team_a, p_team_b, match_status_text
                        ) VALUES (
                            ?, 'Sri Lanka tour of India, 2026', 'ODI', 'IND', 'SL', 'wankhede',
                            ?, 'LIVE_BALL_BY_BALL', 2, 311, 5, 33, 0, 400,
                            'SL', 311, 5, 50.0, 'IND', 223, 1, 33.0,
                            75.0, 25.0, 'India need 89 runs'
                        )
                        """,
                        (mid, sched),
                    )
                    await conn.commit()

                    provider = CricApiSquadProvider(api_key="paid-key-chase", fallback_key="free-key")
                    payload = {
                        "status": "success",
                        "info": {"hitsToday": 20, "hitsLimit": 2000},
                        "data": [
                            {
                                "id": cid,
                                "series": "Sri Lanka tour of India, 2026",
                                "matchType": "odi",
                                "ms": "live",
                                "status": "India need 85 runs",
                                "dateTimeGMT": sched,
                                "t1": "India [IND]",
                                "t2": "Sri Lanka [SL]",
                                "t1s": "227/1 (33.4)",
                                "t2s": "311/5 (50)",
                            }
                        ],
                    }
                    with patch(
                        "backend.scraper.providers.cricapi_provider.httpx.Client",
                        side_effect=lambda *a, **kw: _MockClient(payload),
                    ), patch.object(
                        provider, "fetch_match_toss_and_venue", return_value={"status": "success", "venue_id": "wankhede", "venue_name": "Wankhede Stadium, Mumbai"}
                    ):
                        provider._cached_live_scores_time = 0.0
                        await provider.sync_live_senior_mens_matches(conn)

                    async with conn.execute(
                        "SELECT current_score, current_wickets, current_overs, current_balls, target_runs FROM matches WHERE id = ?",
                        (mid,),
                    ) as cur:
                        row = await cur.fetchone()
                    self.assertEqual(row["current_score"], 227)
                    self.assertEqual(row["current_wickets"], 1)
                    self.assertEqual(row["current_overs"], 33)
                    self.assertEqual(row["current_balls"], 4)
                    self.assertEqual(row["target_runs"], 312)
                finally:
                    if conn is not None:
                        await conn.close()
                    db_mod.DB_PATH = orig_path

        asyncio.run(_scenario())

    def test_test_matches_disabled_by_default_to_save_api_quota(self):
        """TEST matches must be excluded by default across CricAPI fixtures, live sync (0 match_info calls), and GET /api/matches."""
        import asyncio
        import tempfile
        from datetime import datetime, timezone
        from pathlib import Path
        from unittest.mock import patch, MagicMock
        import aiosqlite
        from fastapi.testclient import TestClient
        import backend.main as main_mod
        from backend.scraper.providers import cricapi_provider as cap_mod

        self.assertFalse(cap_mod.ENABLE_TEST_MATCH_PREDICTIONS)

        class _MockResp:
            def __init__(self, payload):
                self.status_code = 200
                self._payload = payload
            def json(self):
                return self._payload

        class _MockClient:
            def __init__(self, payload):
                self._payload = payload
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def get(self, *a, **kw):
                return _MockResp(self._payload)

        now_iso = datetime.now(timezone.utc).isoformat()
        mixed_payload = {
            "status": "success",
            "info": {"hitsToday": 20, "hitsLimit": 2000},
            "data": [
                {
                    "id": "aaaaaaaa-1111-2222-3333-444444444444",
                    "series": "New Zealand tour of Australia 2026 - 2nd Test",
                    "matchType": "test",
                    "ms": "live",
                    "status": "Day 2: Session 1 - Australia lead by 40 runs",
                    "dateTimeGMT": now_iso,
                    "t1": "Australia [AUS]",
                    "t2": "New Zealand [NZ]",
                    "t1s": "250/6 (78.0)",
                    "t2s": "210/10 (65.0)",
                },
                {
                    "id": "bbbbbbbb-1111-2222-3333-444444444444",
                    "series": "Sri Lanka tour of India 2026 - 1st ODI",
                    "matchType": "odi",
                    "ms": "live",
                    "status": "India need 74 runs",
                    "dateTimeGMT": now_iso,
                    "t1": "India [IND]",
                    "t2": "Sri Lanka [SL]",
                    "t1s": "238/1 (36.0)",
                    "t2s": "311/5 (50)",
                },
            ],
        }

        provider = cap_mod.CricApiSquadProvider(api_key="paid-key-test", fallback_key="free-key")
        with patch(
            "backend.scraper.providers.cricapi_provider.requests.get",
            return_value=_MockResp(mixed_payload),
        ), patch(
            "backend.scraper.providers.cricapi_provider.httpx.Client",
            side_effect=lambda *a, **kw: _MockClient(mixed_payload),
        ):
            fixtures = provider.sync_senior_international_fixtures(force=True)
            self.assertEqual(len(fixtures), 1)
            self.assertEqual(fixtures[0]["format"], "ODI")

            live_scores = provider.fetch_live_senior_scores(force=True)
            self.assertEqual(len(live_scores), 1)
            self.assertEqual(live_scores[0]["match_type"], "odi")

        async def _check_sync_and_api():
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_db = Path(tmpdir) / "no_test.db"
                orig_path = db_mod.DB_PATH
                db_mod.DB_PATH = tmp_db
                conn = None
                try:
                    await db_mod.init_db()
                    conn = await aiosqlite.connect(str(tmp_db))
                    conn.row_factory = aiosqlite.Row
                    await conn.execute(
                        "INSERT INTO teams (id, name, short_name, color) VALUES "
                        "('AUS', 'Australia', 'AUS', '#eab308'), ('NZ', 'New Zealand', 'NZ', '#111827'), "
                        "('IND', 'India', 'IND', '#2563eb'), ('SL', 'Sri Lanka', 'SL', '#1d4ed8')"
                    )
                    await conn.execute(
                        "INSERT INTO venues (id, name, city, country, region_cluster, pitch_type) VALUES "
                        "('adelaide', 'Adelaide Oval', 'Adelaide', 'Australia', 'sena', 'bouncy'), "
                        "('ahmedabad', 'Narendra Modi Stadium', 'Ahmedabad', 'India', 'subcontinent', 'bouncy')"
                    )
                    # Pre-seed one TEST and one ODI live match in DB
                    await conn.execute(
                        "INSERT INTO matches (id, series_name, format, team_a_id, team_b_id, venue_id, scheduled_start, state, p_team_a, p_team_b) VALUES "
                        "('m_test_1', 'AUS vs NZ Test', 'TEST', 'AUS', 'NZ', 'adelaide', ?, 'LIVE_BALL_BY_BALL', 55.0, 30.0), "
                        "('m_odi_1', 'IND vs SL ODI', 'ODI', 'IND', 'SL', 'ahmedabad', ?, 'LIVE_BALL_BY_BALL', 72.0, 28.0)",
                        (now_iso, now_iso),
                    )
                    await conn.commit()

                    # Verify sync_live_senior_mens_matches makes ZERO match_info calls for TEST matches
                    mock_info = MagicMock(return_value={})
                    test_only_live = [
                        {
                            "cricapi_id": "aaaaaaaa-1111-2222-3333-444444444444",
                            "series_name": "New Zealand tour of Australia 2026 - 2nd Test",
                            "team_a_code": "AUS",
                            "team_b_code": "NZ",
                            "team_a_name": "Australia [AUS]",
                            "team_b_name": "New Zealand [NZ]",
                            "team_a_score": {"runs": 250, "wickets": 6, "overs": 78, "balls": 0},
                            "team_b_score": {"runs": 210, "wickets": 10, "overs": 65, "balls": 0},
                            "status_text": "Day 2: Session 1 - Australia lead by 40 runs",
                            "match_type": "test",
                            "date_time_gmt": now_iso,
                            "ms": "live",
                        }
                    ]
                    with patch.object(provider, "fetch_live_senior_scores", return_value=test_only_live), \
                         patch.object(provider, "fetch_match_toss_and_venue", mock_info):
                        updated = await provider.sync_live_senior_mens_matches(conn)
                    self.assertEqual(updated, [])
                    mock_info.assert_not_called()
                finally:
                    if conn is not None:
                        await conn.close()

                # Verify GET /api/matches excludes TEST matches
                main_mod._RESPONSE_CACHE.clear()
                client = TestClient(main_mod.app)
                resp = client.get("/api/matches")
                self.assertEqual(resp.status_code, 200)
                ids = [m["id"] for m in resp.json()]
                self.assertIn("m_odi_1", ids)
                self.assertNotIn("m_test_1", ids)
                db_mod.DB_PATH = orig_path

        asyncio.run(_check_sync_and_api())

    def test_batting_resource_tank_drops_below_100_after_first_wicket_in_death_overs(self):
        """Reproduces IND vs SL 3rd ODI where 1 wicket down at 36+ overs showed 100% Batting Resource Tank."""
        from backend.engine.stage4_live import evaluate_quality_resource_tanks

        xi = [
            {"id": f"p{i}", "name": f"Batter {i}", "batting_order": i, "is_confirmed_xi": 1,
             "role": "batter" if i <= 7 else "bowler", "bat_score": 68.0 if i <= 7 else 28.0,
             "phase_powerplay": 48.0, "phase_middle": 66.0, "phase_death": 74.0,
             "death_batting_rating": 72.0 if 5 <= i <= 7 else 45.0,
             "dismissal": "c wk b bowler" if i == 1 else ("batting" if i in (2, 3) else "")}
            for i in range(1, 12)
        ]
        res_mid = evaluate_quality_resource_tanks(
            wickets=1, dugout_players=xi, bowlers=[], overs_bowled=36.0, match_format="ODI"
        )
        res_death = evaluate_quality_resource_tanks(
            wickets=1, dugout_players=xi, bowlers=[], overs_bowled=44.0, match_format="ODI"
        )
        self.assertLess(res_mid["batting_tank_pct"], 95.0)
        self.assertGreater(res_mid["batting_tank_pct"], 70.0)
        self.assertLess(res_death["batting_tank_pct"], 95.0)
        self.assertGreater(res_death["batting_tank_pct"], 70.0)

    def test_analytics_venue_intelligence_extraction_fallback_ebi_and_dew(self):
        """Verifies canonical slug, seasonal vs format_breakdowns fallback, toss shrinkage, EBI curve, tail chase penalty, and ERA5 dew window."""
        from backend.engine.analytics_venue_intelligence import (
            build_ui_venue_telemetry,
            canonical_analytics_venue_id,
            compute_tail_chase_penalty_log_odds,
            evaluate_era5_dew_state,
            extract_seasonal_venue_context,
            interpolate_ebi_remaining_metrics,
        )

        self.assertEqual(canonical_analytics_venue_id("Sardar Patel Stadium, Motera"), "v_sardar_patel_stadium__motera")
        self.assertEqual(canonical_analytics_venue_id("Feroz Shah Kotla"), "v_feroz_shah_kotla")

        sample_venue = {
            "id": "v_narendra_modi_stadium__ahmed",
            "name": "Narendra Modi Stadium, Ahmedabad",
            "city": "Ahmedabad",
            "country": "India",
            "volatility": 64.0,
            "format_breakdowns": {
                "ODI_DN": {"matches": 9, "avg_1st_innings": 251.1, "decided_matches": 9, "bat1st_win_pct": 55.6, "pitch_type": "BOUNCY"},
            },
            "seasonal_pitch_profiles": {
                "ODI": {
                    "Q4 (Oct-Dec)": {
                        "total_matches": 8,
                        "dominant_pitch": "BOUNCY",
                        "captains_call": {
                            "code": "FIELD_FIRST",
                            "verdict": "Win Toss & Field First",
                            "bat1st_wins": 3,
                            "chase_wins": 5,
                            "decided_matches": 8,
                            "bat1st_win_pct": 37.5,
                            "weighted_bat1st_win_pct": 40.0,
                        },
                        "scores": {
                            "avg_inn1": 256.0,
                            "avg_inn2": 238.0,
                            "high_inn1_defended": 286.0,
                            "high_inn2_chased": 283.0,
                        },
                        "ebi": {
                            "inn1_weighted": 47.4,
                            "inn2_weighted": 57.8,
                            "delta": 10.4,
                            "inn1_label": "Balanced",
                            "inn2_label": "Batting-Friendly",
                            "max_overs": 50,
                            "curve_inn1": [[0, 38.0], [25, 52.0], [50, 62.0]],
                            "curve_inn2": [[0, 50.0], [25, 60.0], [50, 68.0]],
                        },
                        "dew": {
                            "dew_severity": "HEAVY",
                            "dew_prob_pct": 78.0,
                            "eve_temp_c": 24.0,
                            "eve_rh_pct": 82.0,
                            "by_condition": {
                                "ODI_DN": {"onset_time": "~19:25 Local", "inning": "2nd Innings", "over_est": "~Over 17"},
                                "ODI_DAY": {"onset_time": "Dry Daytime", "inning": "Minimal", "over_est": "—"},
                            },
                        },
                    },
                    "Q2 (Apr-Jun)": {
                        "total_matches": 2,  # < 3 -> must fall back to format_breakdowns
                        "captains_call": {"decided_matches": 2, "weighted_bat1st_win_pct": 100.0},
                    },
                }
            },
        }

        # Q4 seasonal extraction
        ctx_q4 = extract_seasonal_venue_context(sample_venue, "ODI", match_date="2026-12-19", is_day_night=True)
        self.assertEqual(ctx_q4["source"], "seasonal")
        self.assertEqual(ctx_q4["quarter"], "Q4 (Oct-Dec)")
        self.assertAlmostEqual(ctx_q4["captains_call"]["shrunk_bat1st_win_pct"], 40.0, places=1)
        self.assertGreater(ctx_q4["volatility_scale"], 1.0)

        # Q2 (<3 matches) must cleanly fall back to format_breakdowns
        ctx_q2 = extract_seasonal_venue_context(sample_venue, "ODI", match_date="2026-05-15", is_day_night=True)
        self.assertEqual(ctx_q2["source"], "format_breakdown")
        self.assertAlmostEqual(ctx_q2["scores"]["avg_inn1"], 251.1, places=1)

        # EBI remaining-overs interpolation (curve rises later -> remaining_mult > 1.0)
        ebi_m = interpolate_ebi_remaining_metrics(ctx_q4["ebi"]["curve_inn2"], current_over=25.0, max_overs=50.0)
        self.assertGreater(ebi_m["rem_run_rate_mult"], 1.0)
        self.assertLess(ebi_m["rem_wicket_hazard_mult"], 1.0)

        # Tail chase penalty activates above high_inn2_chased (283) and is <= 0
        self.assertEqual(compute_tail_chase_penalty_log_odds(ctx_q4, target=270, current_innings=2), 0.0)
        self.assertLess(compute_tail_chase_penalty_log_odds(ctx_q4, target=330, current_innings=2), 0.0)

        # ERA5 dew activates past Over 17 in 2nd innings for ODI_DN, not before Over 17
        dew_before = evaluate_era5_dew_state(ctx_q4, current_innings=2, current_over=10.0)
        dew_after = evaluate_era5_dew_state(ctx_q4, current_innings=2, current_over=22.0)
        self.assertFalse(dew_before["is_active"])
        self.assertTrue(dew_after["is_active"])
        self.assertLess(dew_after["spin_wicket_threat_mult"], 0.95)
        self.assertGreater(dew_after["chase_log_odds_boost"], 0.0)

        # UI telemetry payload includes EBI, seasonal par, and dew arrival window
        ui = build_ui_venue_telemetry(ctx_q4, current_innings=2, current_over=22.0)
        self.assertEqual(ui["dew"]["onset_time"], "~19:25 Local")
        self.assertTrue(ui["dew"]["is_active_now"])
        self.assertEqual(ui["ebi"]["delta"], 10.4)
        self.assertEqual(ui["seasonal_par"]["avg_inn1"], 256.0)


if __name__ == "__main__":
    unittest.main()
