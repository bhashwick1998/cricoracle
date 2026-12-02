import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from backend.engine.live_pitch_classifier import LivePitchClassifier
from backend.engine.player_projections import (
    STAGE3_FROZEN_MODEL_VERSION,
    build_frozen_stage3_snapshot,
)
from backend.engine.scorecard_delivery_reconstructor import build_deliveries_from_scorecard
from backend.engine.stage3_ground_pitch_model import compute_stage3_dual_first_innings_projections
from backend.engine.stage3_xi_locked import calculate_stage3_xi_locked
from backend.engine.stage4_live import calculate_stage4_live, resolve_break_frozen_probs


def _make_xi(team_prefix: str, bat_avg: float, sr: float, bowl_avg: float, econ: float, adapt: float):
    players = []
    for idx in range(11):
        role = "BATTER" if idx < 5 else ("ALLROUNDER" if idx < 7 else "BOWLER")
        players.append(
            {
                "id": f"{team_prefix}_p{idx}",
                "name": f"{team_prefix} Player {idx}",
                "role": role,
                "batting_avg": bat_avg if idx < 7 else max(10.0, bat_avg * 0.35),
                "strike_rate": sr if idx < 7 else max(55.0, sr * 0.7),
                "bowling_avg": bowl_avg if idx >= 5 else 99.0,
                "economy": econ if idx >= 5 else 9.0,
                "bowling_style": "Right-arm fast-medium" if idx % 2 == 0 else "Slow left-arm orthodox",
                "is_playing_xi": True,
                "country_pitch_adaptability": {
                    "IND": adapt,
                    "NZ": adapt,
                    "AUS": adapt,
                    "ENG": adapt,
                },
            }
        )
    return players


class TestStage4StabilityAndStage3P0(unittest.TestCase):
    def test_stage3_calibrated_p0_not_stuck_at_50_50_on_mismatched_xis(self):
        xi_strong = _make_xi("IND", bat_avg=49.0, sr=146.0, bowl_avg=20.0, econ=6.6, adapt=88.0)
        xi_weak = _make_xi("NAM", bat_avg=24.0, sr=112.0, bowl_avg=36.0, econ=9.2, adapt=48.0)

        for fmt in ("T20I", "ODI", "TEST"):
            dual = compute_stage3_dual_first_innings_projections(
                fmt=fmt,
                team_a_id="IND",
                team_b_id="NAM",
                xi_a=xi_strong,
                xi_b=xi_weak,
                venue_name="Wankhede Stadium",
                city="Mumbai",
                venue_id="wankhede",
                toss_winner_id="IND",
                toss_decision="bat",
            )
            self.assertIn("p0_team_a", dual)
            self.assertIn("p0_team_b", dual)
            self.assertIn("p0_draw", dual)
            self.assertGreater(dual["p0_team_a"], dual["p0_team_b"] + 5.0, f"Expected P0 separation in {fmt}")

            xi_res = calculate_stage3_xi_locked(
                confirmed_xi_a=xi_strong,
                confirmed_xi_b=xi_weak,
                toss_winner_id="IND",
                toss_decision="bat",
                venue={"id": "wankhede", "name": "Wankhede Stadium", "city": "Mumbai", "country": "India", "pitch_type": "balanced"},
                team_a_id="IND",
                team_b_id="NAM",
                p2_squad_prob_a=50.0,
                match_format=fmt,
                use_ground_pitch_model=True,
            )
            self.assertGreater(xi_res["p_team_a"], 55.0, f"Stale 50.0 p2 must not pin {fmt} P0 to 50%")
            self.assertAlmostEqual(
                xi_res["p_team_a"] + xi_res["p_team_b"] + xi_res.get("p_draw", 0.0),
                100.0,
                delta=0.25,
            )

        snapshot = build_frozen_stage3_snapshot(
            match_data={
                "id": "m_test_snapshot_p0",
                "match_format": "ODI",
                "team_a_id": "IND",
                "team_b_id": "NAM",
                "venue_id": "wankhede",
                "venue_name": "Wankhede Stadium",
                "venue_city": "Mumbai",
                "toss_winner_id": "IND",
                "toss_decision": "bat",
            },
            team_a_squad=xi_strong,
            team_b_squad=xi_weak,
            venue_profile={"id": "wankhede", "name": "Wankhede Stadium", "city": "Mumbai", "country": "India", "pitch_type": "balanced"},
        )
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot["model_version"], STAGE3_FROZEN_MODEL_VERSION)
        self.assertEqual(STAGE3_FROZEN_MODEL_VERSION, "stage3_6signal_v4")
        self.assertIn("p0_team_a", snapshot)
        self.assertGreater(snapshot["p0_team_a"], 55.0)

    def test_live_pitch_classifier_80_over_phase_and_kalman_hysteresis(self):
        lpc = LivePitchClassifier()
        r_over82 = lpc.classify_live_pitch(
            venue_id="hagley_oval",
            match_format="TEST",
            current_overs=82,
            current_balls=3,
            current_score=280,
            current_wickets=6,
        )
        self.assertEqual(r_over82["phase_id"], "P3")
        self.assertIn("pitch_state", r_over82)
        prior_state = r_over82["pitch_state"]

        # Single noisy seam/green poll after stable balanced state must not instantaneously flip pitch_type
        noisy_deliveries = [
            {"over": 83, "ball": i + 1, "runs_off_bat": 0, "extras": 0, "is_wicket": (i == 2), "commentary": "edge and seam movement"}
            for i in range(6)
        ]
        r_noisy = lpc.classify_live_pitch(
            venue_id="hagley_oval",
            match_format="TEST",
            current_overs=83,
            current_balls=6,
            current_score=280,
            current_wickets=7,
            deliveries=noisy_deliveries,
            previous_pitch_state=prior_state,
        )
        self.assertEqual(
            r_noisy["classified_pitch_type"],
            prior_state["pitch"],
            "Hysteresis + Kalman blend should resist single-poll noisy flip",
        )

    def test_scorecard_delivery_reconstructor_caps_and_clean_text(self):
        batters = [{"id": "b1", "name": "Batter One", "runs": 120, "balls": 65, "fours": 12, "sixes": 6}]
        bowlers = [{"id": "bw1", "name": "Bowler One", "overs": 4.0, "runs": 32, "wickets": 1}]

        t20_rows = build_deliveries_from_scorecard(
            match_id="m_t20_cap",
            innings_num=1,
            batters=batters,
            bowlers=bowlers,
            total_overs=120.5,
            total_runs=220,
            total_wickets=5,
            team_bat="AUS",
            team_bowl="ENG",
            match_format="T20I",
        )
        self.assertTrue(len(t20_rows) <= 120)
        self.assertTrue(all(0 <= d["over"] < 20 for d in t20_rows), "T20I reconstructed overs must remain < 20")
        self.assertTrue(all(1 <= d["ball"] <= 6 for d in t20_rows))
        self.assertFalse(
            any("beaten outside off" in (d.get("commentary") or "").lower() for d in t20_rows),
            "Clean synthetic commentary must not emit 'beaten outside off'",
        )

        odi_rows = build_deliveries_from_scorecard(
            match_id="m_odi_cap",
            innings_num=1,
            batters=batters,
            bowlers=bowlers,
            total_overs=115.2,
            total_runs=310,
            total_wickets=6,
            team_bat="AUS",
            team_bowl="ENG",
            match_format="ODI",
        )
        self.assertTrue(len(odi_rows) <= 300)
        self.assertTrue(all(0 <= d["over"] < 50 for d in odi_rows), "ODI reconstructed overs must remain < 50")

    def test_stage4_live_wpa_stumps_progress_counterfactual_and_determinism(self):
        striker = {"id": "s1", "name": "Striker", "runs": 45, "balls": 55, "batting_avg": 44.0, "strike_rate": 85.0}
        non_striker = {"id": "s2", "name": "NonStriker", "runs": 28, "balls": 40, "batting_avg": 40.0, "strike_rate": 80.0}
        bowler = {"id": "b1", "name": "Bowler", "bowling_avg": 26.0, "economy": 3.8, "bowling_style": "Right-arm fast"}
        xi_bat = _make_xi("NZ", bat_avg=41.0, sr=85.0, bowl_avg=28.0, econ=4.8, adapt=78.0)
        xi_bowl = _make_xi("IND", bat_avg=45.0, sr=92.0, bowl_avg=25.0, econ=4.5, adapt=82.0)

        for fmt, overs, max_dot_swing in (("TEST", 84, 1.85), ("ODI", 24, 3.55), ("T20I", 12, 5.05)):
            base_kwargs = dict(
                innings=1,
                score=260 if fmt != "T20I" else 110,
                wickets=4 if fmt != "T20I" else 2,
                overs=overs,
                balls=3,
                target=0,
                striker=striker,
                non_striker=non_striker,
                bowler=bowler,
                team_a_batting=True,
                p0_pre_match=48.0,
                previous_p_team_a=50.5,
                dugout_players=xi_bat[:5],
                bowlers_list=xi_bowl[5:],
                team_a="NZ",
                team_b="IND",
                match_format=fmt,
                live_pitch_type="balanced",
                prev_innings=1,
                prev_score=260 if fmt != "T20I" else 110,
                prev_wickets=4 if fmt != "T20I" else 2,
                prev_overs=overs,
                prev_balls=2,
                is_progress_step=True,
            )

            res1 = calculate_stage4_live(**base_kwargs)
            res2 = calculate_stage4_live(**base_kwargs)
            self.assertEqual(res1["p_team_a"], res2["p_team_a"], f"Deterministic SHA-256 seed failed for {fmt}")
            self.assertEqual(res1["wpa"], res2["wpa"], f"Deterministic WPA failed for {fmt}")
            self.assertLessEqual(
                abs(res1["wpa"]),
                max_dot_swing,
                f"Single non-wicket dot ball WPA swing exceeded counterfactual bound in {fmt}: {res1['wpa']}",
            )

            # Stumps / break must always produce 0.0 WPA
            stumps_kwargs = dict(base_kwargs)
            stumps_kwargs["is_stumps"] = True
            res_stumps = calculate_stage4_live(**stumps_kwargs)
            self.assertEqual(res_stumps["wpa"], 0.0, f"Stumps WPA must be 0.0 in {fmt}")

            # Non-progress / duplicate poll must always produce 0.0 WPA
            noop_kwargs = dict(base_kwargs)
            noop_kwargs["prev_balls"] = 3
            noop_kwargs["is_progress_step"] = False
            res_noop = calculate_stage4_live(**noop_kwargs)
            self.assertEqual(res_noop["wpa"], 0.0, f"Non-progress WPA must be 0.0 in {fmt}")

    def test_resolve_break_frozen_probs_rejects_unnormalized_test_draw_stacking(self):
        corrupt_row = {"p_team_a": 50.5, "p_team_b": 49.5, "p_draw": 39.4}
        clean_res = {"p_team_a": 41.3, "p_team_b": 40.5, "p_draw": 18.2}
        pa, pb, pd = resolve_break_frozen_probs(corrupt_row, clean_res, "TEST")
        self.assertAlmostEqual(pa + pb + pd, 100.0, delta=0.1)
        self.assertEqual((pa, pb, pd), (41.3, 40.5, 18.2))

        valid_row = {"p_team_a": 41.3, "p_team_b": 40.5, "p_draw": 18.2}
        pa2, pb2, pd2 = resolve_break_frozen_probs(valid_row, {"p_team_a": 60.0, "p_team_b": 30.0, "p_draw": 10.0}, "TEST")
        self.assertEqual((pa2, pb2, pd2), (41.3, 40.5, 18.2))

    def test_all_out_omitted_wickets_parsed_as_10_not_0(self):
        from backend.scraper.providers.cricapi_provider import CricApiSquadProvider
        prov = CricApiSquadProvider(api_key="test_dummy")
        # Completed 1st innings like "108 (16.5)" in AUS vs ENG T20I must parse as 108/10, not 108/0
        sc_done = prov.parse_score_string("108 (16.5)", is_completed=True, is_declared=False)
        self.assertEqual(sc_done["runs"], 108)
        self.assertEqual(sc_done["wickets"], 10)
        self.assertEqual(sc_done["overs"], 16)
        self.assertEqual(sc_done["balls"], 5)
        sc_allout = prov.parse_score_string("108 all out (16.5)")
        self.assertEqual(sc_allout["wickets"], 10)

    def test_stage4_calibrated_innings1_bounds_and_determinism(self):
        from backend.engine.stage4_calibrator import predict_innings1_calibrated

        xi_bat = _make_xi("IND", bat_avg=45.0, sr=135.0, bowl_avg=26.0, econ=5.2, adapt=82.0)
        xi_bowl = _make_xi("AUS", bat_avg=43.0, sr=128.0, bowl_avg=25.0, econ=5.0, adapt=80.0)
        for fmt, sc, wk, ov in (("T20I", 38, 1, 4.0), ("ODI", 52, 2, 10.0), ("TEST", 68, 2, 20.0)):
            r1 = predict_innings1_calibrated(
                fmt=fmt,
                score=sc,
                wickets=wk,
                overs_f=ov,
                p0_bat_dec=0.55,
                bat_team="IND",
                bowl_team="AUS",
                venue_name="Melbourne Cricket Ground",
                live_pitch_type="balanced",
                striker=xi_bat[0],
                non_striker=xi_bat[1],
                bowler=xi_bowl[8],
                dugout_players=xi_bat[2:],
                bowlers_list=xi_bowl[6:],
            )
            r2 = predict_innings1_calibrated(
                fmt=fmt,
                score=sc,
                wickets=wk,
                overs_f=ov,
                p0_bat_dec=0.55,
                bat_team="IND",
                bowl_team="AUS",
                venue_name="Melbourne Cricket Ground",
                live_pitch_type="balanced",
                striker=xi_bat[0],
                non_striker=xi_bat[1],
                bowler=xi_bowl[8],
                dugout_players=xi_bat[2:],
                bowlers_list=xi_bowl[6:],
            )
            self.assertIsNotNone(r1)
            self.assertEqual(r1, r2)
            self.assertGreaterEqual(r1["proj_score"], sc)
            self.assertGreaterEqual(r1["proj_low"], sc)
            self.assertGreater(r1["proj_high"], r1["proj_low"])
            self.assertTrue(0.02 <= r1["p_bat_win"] <= 0.98)

    def test_stage4_calibrated_innings2_chase_bounds_determinism_and_dls_sensitivity(self):
        from backend.engine.stage4_calibrator import predict_innings2_chase_calibrated

        xi_chase = _make_xi("IND", bat_avg=45.0, sr=135.0, bowl_avg=26.0, econ=5.2, adapt=82.0)
        xi_defend = _make_xi("AUS", bat_avg=43.0, sr=128.0, bowl_avg=25.0, econ=5.0, adapt=80.0)
        sample_delivs = [
            {"over": ov, "ball": b, "runs_batter": 1 if b % 2 else 4, "extras": 0, "is_wicket": False, "bowler": "A Zampa"}
            for ov in range(1, 5)
            for b in range(1, 7)
        ]

        for fmt, sc_ahead, sc_behind, wk, ov, target, inn1 in (
            ("T20I", 82, 52, 1, 8.0, 175, 174),
            ("ODI", 138, 92, 2, 20.0, 290, 289),
        ):
            r_ahead_1 = predict_innings2_chase_calibrated(
                fmt=fmt,
                score=sc_ahead,
                wickets=wk,
                overs_f=ov,
                target=target,
                inn1_score=inn1,
                p0_chase_dec=0.52,
                chase_team="IND",
                defend_team="AUS",
                venue_name="Wankhede Stadium, Mumbai",
                live_pitch_type="flat",
                striker=xi_chase[0],
                non_striker=xi_chase[1],
                bowler=xi_defend[8],
                dugout_players=xi_chase[2:],
                bowlers_list=xi_defend[6:],
                is_day_night=True,
                dew_factor=0.65,
                deliveries=sample_delivs,
            )
            r_ahead_2 = predict_innings2_chase_calibrated(
                fmt=fmt,
                score=sc_ahead,
                wickets=wk,
                overs_f=ov,
                target=target,
                inn1_score=inn1,
                p0_chase_dec=0.52,
                chase_team="IND",
                defend_team="AUS",
                venue_name="Wankhede Stadium, Mumbai",
                live_pitch_type="flat",
                striker=xi_chase[0],
                non_striker=xi_chase[1],
                bowler=xi_defend[8],
                dugout_players=xi_chase[2:],
                bowlers_list=xi_defend[6:],
                is_day_night=True,
                dew_factor=0.65,
                deliveries=sample_delivs,
            )
            r_behind = predict_innings2_chase_calibrated(
                fmt=fmt,
                score=sc_behind,
                wickets=wk + 2,
                overs_f=ov,
                target=target,
                inn1_score=inn1,
                p0_chase_dec=0.52,
                chase_team="IND",
                defend_team="AUS",
                venue_name="Wankhede Stadium, Mumbai",
                live_pitch_type="flat",
                striker=xi_chase[0],
                non_striker=xi_chase[1],
                bowler=xi_defend[8],
                dugout_players=xi_chase[2:],
                bowlers_list=xi_defend[6:],
                is_day_night=True,
                dew_factor=0.65,
                deliveries=sample_delivs,
            )
            self.assertIsNotNone(r_ahead_1)
            self.assertIsNotNone(r_behind)
            self.assertEqual(r_ahead_1, r_ahead_2)
            self.assertTrue(0.01 <= r_ahead_1["p_chase_win"] <= 0.99)
            self.assertTrue(0.01 <= r_behind["p_chase_win"] <= 0.99)
            self.assertGreater(r_ahead_1["p_chase_win"], r_behind["p_chase_win"])

    def test_stage4_live_innings2_chase_auto_dew_and_wpa_bounds(self):
        striker = {"id": "s1", "name": "R Sharma", "runs": 42, "balls": 28, "batting_avg": 45.0, "strike_rate": 138.0}
        non_striker = {"id": "s2", "name": "V Kohli", "runs": 35, "balls": 26, "batting_avg": 52.0, "strike_rate": 132.0}
        bowler = {"id": "b1", "name": "A Zampa", "bowling_avg": 24.0, "economy": 6.4, "bowling_style": "Right-arm legbreak"}
        xi_bat = _make_xi("IND", bat_avg=45.0, sr=132.0, bowl_avg=26.0, econ=5.2, adapt=82.0)
        xi_bowl = _make_xi("AUS", bat_avg=42.0, sr=125.0, bowl_avg=25.0, econ=5.0, adapt=80.0)
        recent_delivs = [
            {
                "over": ov,
                "ball": b,
                "runs_batter": 4 if b in (2, 5) else 1,
                "extras": 1 if b == 3 else 0,
                "is_wicket": False,
                "bowler": "A Zampa",
                "bowler_type": "spinner",
            }
            for ov in range(5, 11)
            for b in range(1, 7)
        ]
        humid_weather = {
            "temp_c": 26.5,
            "relative_humidity_pct": 89.0,
            "wind_speed_kmh": 4.0,
        }

        for fmt, sc, wk, ov, target, inn1, max_dot_swing in (
            ("T20I", 88, 2, 10, 178, 177, 5.05),
            ("ODI", 145, 3, 24, 286, 285, 3.55),
        ):
            kwargs = dict(
                innings=2,
                score=sc,
                wickets=wk,
                overs=ov,
                balls=3,
                target=target,
                innings_1_score=inn1,
                striker=striker,
                non_striker=non_striker,
                bowler=bowler,
                team_a_batting=True,
                p0_pre_match=52.0,
                previous_p_team_a=58.0,
                dugout_players=xi_bat[2:7],
                bowlers_list=xi_bowl[6:],
                team_a="IND",
                team_b="AUS",
                match_format=fmt,
                live_pitch_type="flat",
                venue_name="Wankhede Stadium, Mumbai",
                is_day_night=True,
                dew_factor=0.0,
                dew_intelligence=None,
                weather_report=humid_weather,
                deliveries=recent_delivs,
                prev_innings=2,
                prev_score=sc,
                prev_wickets=wk,
                prev_overs=ov,
                prev_balls=2,
                is_progress_step=True,
            )
            res1 = calculate_stage4_live(**kwargs)
            res2 = calculate_stage4_live(**kwargs)
            self.assertEqual(res1["p_team_a"], res2["p_team_a"])
            self.assertEqual(res1["wpa"], res2["wpa"])
            self.assertIsInstance(res1.get("dew_intelligence"), dict)
            self.assertGreater(res1.get("dew_factor", 0.0), 0.0)
            self.assertGreater(res1.get("spin_grip_penalty_pct", 0.0), 0.0)
            self.assertTrue(0.5 <= res1["p_team_a"] <= 99.5)
            self.assertLessEqual(abs(res1["wpa"]), max_dot_swing)

    def test_test_stumps_session_forecast_aligned_with_stage4_total(self):
        import re
        from backend.engine.test_stumps_engine import compute_test_stumps_intelligence

        xi_bat = _make_xi("NZ", bat_avg=40.0, sr=62.0, bowl_avg=31.0, econ=3.2, adapt=78.0)
        xi_bowl = _make_xi("IND", bat_avg=42.0, sr=64.0, bowl_avg=26.0, econ=2.9, adapt=80.0)
        venue = {"name": "Hagley Oval", "pitch_type": "balanced"}

        # 246/5 overnight with Stage 4 projected total 324 (5 wickets remaining across tail)
        match_5w = {
            "id": "m_nz_ind_2026_test_2",
            "format": "TEST",
            "state": "LIVE_BALL_BY_BALL",
            "team_a_id": "NZ",
            "team_b_id": "IND",
            "team_a_name": "New Zealand",
            "team_b_name": "India",
            "current_innings": 1,
            "current_score": 246,
            "current_wickets": 5,
            "current_overs": 85.0,
            "par_score_projected": 324,
            "par_score_min": 289,
            "par_score_max": 364,
            "is_stumps": 1,
            "stumps_day": 1,
            "match_status_text": "Day 1: Stumps",
            "active_pitch_type": "balanced",
        }
        st_5w = compute_test_stumps_intelligence(match_5w, xi_bat, xi_bowl, venue)
        mf_5w = st_5w["morning_session_forecast"]
        self.assertIsNotNone(mf_5w)
        m_lunch = re.search(r"~(\d+)/(\d+)", mf_5w["lunch_score_target"])
        self.assertIsNotNone(m_lunch)
        lunch_runs = int(m_lunch.group(1))
        lunch_wkts = int(m_lunch.group(2))
        self.assertEqual(lunch_wkts, 7)
        self.assertGreater(lunch_runs, 246)
        self.assertLess(lunch_runs, 324)

        # 246/8 overnight with Stage 4 projected total 278 -> all out before lunch
        match_8w = {**match_5w, "current_wickets": 8, "par_score_projected": 278, "par_score_max": 298}
        st_8w = compute_test_stumps_intelligence(match_8w, xi_bat, xi_bowl, venue)
        self.assertIn("~278/10", st_8w["morning_session_forecast"]["lunch_score_target"])

        # 246/2 overnight with Stage 4 projected total 445 -> full morning par 86 -> 332/4 < 445
        match_2w = {**match_5w, "current_wickets": 2, "par_score_projected": 445, "par_score_max": 510}
        st_2w = compute_test_stumps_intelligence(match_2w, xi_bat, xi_bowl, venue)
        self.assertIn("~332/4", st_2w["morning_session_forecast"]["lunch_score_target"])

    def test_sync_stage4_score_and_ranges_unifies_test_outputs(self):
        from backend.main import _sync_stage4_score_and_ranges

        m_row = {
            "id": "m_nz_ind_2026_test_2",
            "format": "TEST",
            "state": "LIVE_BALL_BY_BALL",
            "team_a_id": "NZ",
            "team_b_id": "IND",
            "batting_team_id": "NZ",
            "current_innings": 1,
            "current_score": 246,
            "par_score_projected": 324,
            "par_score_min": 289,
            "par_score_max": 364,
        }
        sp = {
            "live_projection": {"live_projected_final_score": 316, "live_projected_low": 266, "live_projected_high": 375},
            "live_test_innings_progression": {"innings_1": {"live_projected_total": 316, "range": "266 - 375"}, "win_probabilities": {"projected_1st_innings": 316}},
            "current_playing_team_projection": {"team_id": "NZ", "projected_final_score": 316, "projected_range": "266 - 375"},
            "four_stage_progression": {"stage_4_live": {"team_a_par": 316, "active_team_projected_final": 316, "active_team_score_range": "266 - 375"}},
        }
        _sync_stage4_score_and_ranges(m_row, sp)
        self.assertEqual(m_row["par_score_projected"], 324)
        self.assertEqual(m_row["par_score_min"], 289)
        self.assertEqual(m_row["par_score_max"], 364)
        self.assertEqual(sp["four_stage_progression"]["stage_4_live"]["active_team_projected_final"], 324)
        self.assertEqual(sp["four_stage_progression"]["stage_4_live"]["active_team_score_range"], "289 - 364")
        self.assertEqual(sp["live_test_innings_progression"]["innings_1"]["live_projected_total"], 324)
        self.assertEqual(sp["current_playing_team_projection"]["projected_final_score"], 324)

    def test_innings_transition_continuity_across_formats(self):
        from backend.engine.stage4_live import calculate_stage4_live

        # 1. TEST: Inn 1 end (356/10) -> Inn 2 (0/0, 1.0, 5.0, 34.3 107/5)
        r_test_1 = calculate_stage4_live(
            innings=1, score=356, wickets=10, overs=100, balls=0, target=None,
            striker={"name": "A"}, non_striker={"name": "B"}, bowler={"name": "C"},
            team_a_batting=True, p0_pre_match=48.0, previous_p_team_a=53.0,
            dugout_players=[], bowlers_list=[], match_format="TEST", live_pitch_type="balanced",
            innings_1_score=356, match_day=2, is_progress_step=True,
            previous_p_draw=3.0, venue_name="Hagley Oval, Christchurch",
        )
        pa_t, pd_t = r_test_1["p_team_a"], r_test_1["p_draw"]
        r_test_2_start = calculate_stage4_live(
            innings=2, score=0, wickets=0, overs=0, balls=0, target=None,
            striker={"name": "Jaiswal"}, non_striker={"name": "Rahul"}, bowler={"name": "Southee"},
            team_a_batting=False, p0_pre_match=48.0, previous_p_team_a=pa_t, previous_p_draw=pd_t,
            dugout_players=[], bowlers_list=[], match_format="TEST", live_pitch_type="balanced",
            innings_1_score=356, innings_2_score=0, match_day=2,
            prev_innings=1, prev_score=356, prev_wickets=10, prev_overs=100, prev_balls=0,
            is_progress_step=True, venue_name="Hagley Oval, Christchurch",
        )
        self.assertEqual(r_test_2_start["wpa"], 0.0)
        self.assertLess(abs(r_test_2_start["p_team_a"] - pa_t), 3.0)

        r_test_collapse = calculate_stage4_live(
            innings=2, score=107, wickets=5, overs=34, balls=3, target=None,
            striker={"name": "Sundar"}, non_striker={"name": "Jurel"}, bowler={"name": "Southee"},
            team_a_batting=False, p0_pre_match=48.0, previous_p_team_a=r_test_2_start["p_team_a"],
            previous_p_draw=r_test_2_start["p_draw"], dugout_players=[], bowlers_list=[],
            match_format="TEST", live_pitch_type="balanced", innings_1_score=356, innings_2_score=107,
            match_day=2, is_progress_step=True, venue_name="Hagley Oval, Christchurch",
        )
        self.assertGreater(r_test_collapse["p_team_a"], 70.0)

        # 2. ODI & T20I: No Over 1.0 cliff when chasing normal 1st-innings totals
        for fmt, inn1, tgt, checkpoints in (
            ("ODI", 280, 281, [(0, 0, 0), (8, 0, 1), (18, 0, 2), (32, 0, 5)]),
            ("T20I", 180, 181, [(0, 0, 0), (8, 0, 1), (18, 0, 2)]),
        ):
            r_i1 = calculate_stage4_live(
                innings=1, score=inn1, wickets=6, overs=(50 if fmt == "ODI" else 20), balls=0, target=None,
                striker={"name": "A"}, non_striker={"name": "B"}, bowler={"name": "C"},
                team_a_batting=True, p0_pre_match=48.0, previous_p_team_a=55.0,
                dugout_players=[], bowlers_list=[], match_format=fmt, live_pitch_type="balanced",
                innings_1_score=inn1, is_progress_step=True,
            )
            prev_p = r_i1["p_team_a"]
            for idx, (sc, wk, ov) in enumerate(checkpoints):
                r_step = calculate_stage4_live(
                    innings=2, score=sc, wickets=wk, overs=ov, balls=0, target=tgt,
                    striker={"name": "A"}, non_striker={"name": "B"}, bowler={"name": "C"},
                    team_a_batting=False, p0_pre_match=48.0, previous_p_team_a=prev_p,
                    dugout_players=[], bowlers_list=[], match_format=fmt, live_pitch_type="balanced",
                    innings_1_score=inn1,
                    prev_innings=(1 if idx == 0 else 2),
                    prev_score=(inn1 if idx == 0 else checkpoints[idx - 1][0]),
                    prev_wickets=(6 if idx == 0 else 0),
                    prev_overs=((50 if fmt == "ODI" else 20) if idx == 0 else checkpoints[idx - 1][2]),
                    prev_balls=0, is_progress_step=True,
                )
                if idx == 0:
                    self.assertEqual(r_step["wpa"], 0.0)
                self.assertLess(abs(r_step["p_team_a"] - prev_p), 15.0, f"{fmt} jump too large at ov {ov}")
                prev_p = r_step["p_team_a"]

    def test_quality_tank_excludes_dismissed_batters_with_shifted_orders_and_bench(self):
        from backend.engine.stage4_live import evaluate_quality_resource_tanks

        squad = [
            # Multi-innings Cricbuzz batting orders 12..16 already dismissed
            {"id": "p1", "name": "Y Jaiswal", "role": "top_order_batter", "is_confirmed_xi": 1, "batting_order": 12, "is_out": 1, "dismissal": "b Henry", "t20_batting_avg": 36.5, "balls_faced": 6},
            {"id": "p2", "name": "KL Rahul", "role": "wicket_keeper", "is_confirmed_xi": 1, "batting_order": 13, "is_out": 1, "dismissal": "c Conway b Duffy", "t20_batting_avg": 49.5, "balls_faced": 80},
            {"id": "p3", "name": "D Padikkal", "role": "top_order_batter", "is_confirmed_xi": 1, "batting_order": 14, "is_out": 1, "dismissal": "c Blundell b Jamieson", "t20_batting_avg": 28.0, "balls_faced": 20},
            {"id": "p4", "name": "Shubman Gill", "role": "top_order_batter", "is_confirmed_xi": 1, "batting_order": 15, "is_out": 1, "dismissal": "c Latham b Jamieson", "t20_batting_avg": 58.2, "balls_faced": 29},
            {"id": "p5", "name": "RR Pant", "role": "top_order_batter", "is_confirmed_xi": 1, "batting_order": 16, "is_out": 1, "dismissal": "c Jamieson b Duffy", "t20_batting_avg": 28.0, "balls_faced": 39},
            # Active crease batters (#6 & #7)
            {"id": "p6", "name": "W Sundar", "role": "all_rounder", "is_confirmed_xi": 1, "batting_order": 17, "is_out": 0, "dismissal": "batting", "t20_batting_avg": 28.0, "balls_faced": 54, "current_match_runs": 10},
            {"id": "p7", "name": "D Jurel", "role": "top_order_batter", "is_confirmed_xi": 1, "batting_order": 18, "is_out": 0, "dismissal": "batting", "t20_batting_avg": 28.0, "balls_faced": 45, "current_match_runs": 7},
            # Lower-order bowlers yet to bat (#8..#11) with 'Yet to Bat' and schema default 28.0
            {"id": "p8", "name": "Akash Deep", "role": "all_rounder", "is_confirmed_xi": 1, "batting_order": 8, "is_out": 0, "dismissal": "Yet to Bat", "t20_batting_avg": 28.0},
            {"id": "p9", "name": "A Kamboj", "role": "frontline_pacer", "is_confirmed_xi": 1, "batting_order": 9, "is_out": 0, "dismissal": "Yet to Bat", "t20_batting_avg": 28.0},
            {"id": "p10", "name": "J Bumrah", "role": "frontline_pacer", "is_confirmed_xi": 1, "batting_order": 9, "is_out": 0, "dismissal": "Yet to Bat", "t20_batting_avg": 7.5},
            {"id": "p11", "name": "G Brar", "role": "frontline_pacer", "is_confirmed_xi": 1, "batting_order": 10, "is_out": 0, "dismissal": "Yet to Bat", "t20_batting_avg": 28.0},
            # Bench reserves must be excluded
            {"id": "b1", "name": "Rinku Singh", "role": "finisher", "is_confirmed_xi": 0, "batting_order": 99, "is_out": 0, "dismissal": "Yet to Bat", "t20_batting_avg": 58.0},
            {"id": "b2", "name": "H Pandya", "role": "all_rounder", "is_confirmed_xi": 0, "batting_order": 99, "is_out": 0, "dismissal": "Yet to Bat", "t20_batting_avg": 33.8},
        ]
        res = evaluate_quality_resource_tanks(
            wickets=5, dugout_players=squad, bowlers=[], overs_bowled=34.3,
            match_format="TEST", live_pitch_type="balanced", current_innings=2,
        )
        self.assertEqual(res["recognized_batters_left"], 2)
        self.assertEqual(res["tailenders_remaining"], 3)
        self.assertLess(res["batting_tank_pct"], 35.0)
        self.assertGreater(res["batting_tank_pct"], 5.0)

    def test_test_3rd_innings_recovers_from_stale_previous_p_team_a(self):
        from backend.engine.stage4_live import calculate_stage4_live

        r = calculate_stage4_live(
            innings=3,
            score=123,
            wickets=3,
            overs=43,
            balls=1,
            target=None,
            striker={"name": "R Ravindra", "test_batting_avg": 42.0, "test_strike_rate": 58.0},
            non_striker={"name": "D Mitchell", "test_batting_avg": 48.0, "test_strike_rate": 55.0},
            bowler={"name": "J Bumrah", "test_bowling_avg": 20.5, "test_economy": 2.75, "bowling_style": "RF"},
            team_a_batting=True,
            p0_pre_match=58.3,
            previous_p_team_a=44.6,
            dugout_players=[],
            bowlers_list=[],
            match_format="TEST",
            live_pitch_type="green",
            innings_1_score=356,
            innings_2_score=246,
            match_day=3,
            is_stumps=False,
            previous_p_draw=12.7,
            prev_score=123,
            prev_wickets=3,
            prev_overs=43,
            prev_balls=0,
            prev_innings=3,
            is_progress_step=True,
        )
        # NZ leads by 233 runs with 7 wickets in hand in Innings 3 -> NZ must clearly lead (>65%), not stay stuck at 49%
        self.assertGreater(r["p_team_a"], 65.0)
        self.assertLess(r["p_team_b"], 25.0)

    def test_compute_test_overs_and_follow_on_innings_3(self):
        from backend.main import compute_test_overs_and_follow_on

        m = {
            "format": "TEST",
            "current_innings": 3,
            "current_score": 123,
            "current_wickets": 3,
            "current_overs": 43,
            "current_balls": 1,
            "innings_1_team_id": "NZ",
            "innings_1_score": 356,
            "innings_2_team_id": "IND",
            "innings_2_score": 246,
            "match_status_text": "Day 3: 3rd Session - New Zealand lead by 233 runs",
            "stumps_day": 3,
            "is_stumps": 0,
        }
        compute_test_overs_and_follow_on(m)
        self.assertIsNone(m["follow_on_threshold"])
        self.assertEqual(m["follow_on_avoided"], 0)
        self.assertLessEqual(m["overs_left_today"], 30.0)

    def test_scenario_projections_test_innings_3_with_existing_probs(self):
        from backend.engine.player_projections import compute_match_scenario_score_projections

        m = {
            "id": "m_nz_ind_2026_test_2",
            "format": "TEST",
            "state": "LIVE_BALL_BY_BALL",
            "team_a_id": "NZ",
            "team_b_id": "IND",
            "current_innings": 3,
            "current_score": 123,
            "current_wickets": 3,
            "current_overs": 43,
            "current_balls": 1,
            "innings_1_team_id": "NZ",
            "innings_1_score": 356,
            "innings_1_wickets": 10,
            "innings_2_team_id": "IND",
            "innings_2_score": 246,
            "innings_2_wickets": 10,
            "innings_3_team_id": "NZ",
            "innings_3_score": 123,
            "innings_3_wickets": 3,
            "p_team_a": 75.4,
            "p_team_b": 11.9,
            "p_draw": 12.7,
            "stumps_day": 3,
            "match_status_text": "Day 3: 3rd Session - New Zealand lead by 233 runs",
        }
        res = compute_match_scenario_score_projections(
            match_data=m,
            team_a_squad=[],
            team_b_squad=[],
            venue_profile={"venue_par": 310},
            live_pitch_type="green",
        )
        prog = res.get("live_test_innings_progression") or {}
        self.assertEqual(prog.get("current_innings_number"), 3)
        self.assertIsNotNone(prog.get("innings_4", {}).get("chase_expectancy"))

    def test_t20i_probable_range_tight_and_target_narrative_synced(self):
        from backend.engine.player_projections import predict_live_innings_score_monte_carlo
        from backend.main import _sync_stage4_score_and_ranges

        mc = predict_live_innings_score_monte_carlo(
            fmt="T20I",
            curr_score=20,
            curr_wkts=2,
            curr_overs=2,
            curr_balls=0,
            batting_squad=[],
            bowling_squad=[],
            ground_arch="bouncy",
            match_data={"id": "m_test_t20i_rng"},
            n_sims=1000,
        )
        spread = mc["proj_high"] - mc["proj_low"]
        self.assertLessEqual(spread, 65, f"T20I probable range too wide: {mc['proj_low']} - {mc['proj_high']}")
        self.assertGreaterEqual(mc["proj_low"], 20)

        m_row = {
            "id": "m_test_t20i_rng",
            "format": "T20I",
            "state": "LIVE_BALL_BY_BALL",
            "current_innings": 1,
            "current_score": 20,
            "par_score_projected": 128,
            "par_score_min": 104,
            "par_score_max": 154,
        }
        sp = {
            "live_projection": {
                "live_projected_final_score": 138,
                "live_projected_low": 90,
                "live_projected_high": 190,
                "live_status_narrative": "1st Innings In-Play • Target Projected: 139 runs",
            },
            "live_whiteball_progression": {
                "innings_1": {"projected_total": 138, "projected_target": 139, "range": "90 - 190"}
            },
            "current_playing_team_projection": {
                "projected_final_score": 138,
                "projected_range": "90 - 190",
                "live_status_narrative": "1st Innings In-Play • Target Projected: 139 runs",
            },
        }
        _sync_stage4_score_and_ranges(m_row, sp)
        self.assertEqual(sp["current_playing_team_projection"]["projected_final_score"], 128)
        self.assertEqual(sp["current_playing_team_projection"]["projected_range"], "104 - 154")
        self.assertIn("Target Projected: 129 runs", sp["current_playing_team_projection"]["live_status_narrative"])
        self.assertIn("Target Projected: 129 runs", sp["live_projection"]["live_status_narrative"])
        self.assertEqual(sp["live_whiteball_progression"]["innings_1"]["projected_target"], 129)

    def test_test_innings_4_rain_halt_increases_draw_probability(self):
        from backend.engine.stage4_live import calculate_stage4_live

        common_kwargs = dict(
            innings=4,
            score=115,
            wickets=1,
            overs=52,
            balls=0,
            target=418,
            striker={"name": "S Gill", "balls_faced": 45, "batting_hand": "right", "bat_score": 68.0},
            non_striker={"name": "Y Jaiswal", "balls_faced": 60, "batting_hand": "left", "bat_score": 72.0},
            bowler={"name": "T Southee", "bowling_style": "RFM", "bowl_score": 70.0},
            team_a_batting=False,
            p0_pre_match=48.0,
            previous_p_team_a=36.0,
            dugout_players=[],
            bowlers_list=[],
            match_format="TEST",
            live_pitch_type="balanced",
            innings_1_score=356,
            innings_2_score=246,
            match_day=5,
            is_stumps=False,
            previous_p_draw=2.0,
            is_progress_step=True,
        )
        dry_res = calculate_stage4_live(**common_kwargs, overs_lost=0.0, weather_report=None, commentary="Day 5: 1st Session")
        rain_res = calculate_stage4_live(
            **common_kwargs,
            overs_lost=24.0,
            weather_report={
                "condition": "HEAVY_RAIN_STOPPAGE",
                "weather_metrics": {
                    "is_live_interruption": True,
                    "rain_probability_pct": 88.0,
                    "precipitation_mm_hr": 4.2,
                    "cloud_cover_pct": 95.0,
                },
            },
            commentary="Day 5: Play halted due to rain, covers on",
        )
        self.assertGreater(rain_res["p_draw"], dry_res["p_draw"] + 20.0)
        self.assertGreaterEqual(rain_res["p_draw"], 45.0)
        self.assertAlmostEqual(rain_res["p_team_a"] + rain_res["p_team_b"] + rain_res["p_draw"], 100.0, delta=0.3)

    def test_wall_clock_rain_halt_timer_ticks_and_preserves_overs_lost(self):
        import asyncio
        import aiosqlite
        from datetime import datetime, timezone, timedelta
        from backend.scraper.providers.cricapi_provider import update_test_rain_halt_timer, _RAIN_HALT_TIMERS

        async def _run():
            _RAIN_HALT_TIMERS.pop("m_timer_test", None)
            async with aiosqlite.connect(":memory:") as conn:
                t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
                ol0 = await update_test_rain_halt_timer(conn, "m_timer_test", True, False, 0.0, now_utc=t0)
                self.assertEqual(ol0, 0.0)
                ol60 = await update_test_rain_halt_timer(conn, "m_timer_test", True, False, ol0, now_utc=t0 + timedelta(minutes=60))
                self.assertEqual(ol60, 15.0)
                # Play resumes -> timer clears and preserves 15.0 overs lost
                ol_resumed = await update_test_rain_halt_timer(conn, "m_timer_test", False, False, ol60, now_utc=t0 + timedelta(minutes=65))
                self.assertGreaterEqual(ol_resumed, 15.0)
                self.assertNotIn("m_timer_test", _RAIN_HALT_TIMERS)

        asyncio.run(_run())

    def test_zero_ball_p0_lock_and_first_innings_no_dls_par(self):
        from backend.engine.stage4_live import calculate_stage4_live
        from backend.engine.weather_intelligence import detect_and_predict_weather_impact

        res0 = calculate_stage4_live(
            innings=1,
            score=0,
            wickets=0,
            overs=0,
            balls=0,
            target=None,
            striker={"name": "Litton Das", "balls_faced": 0, "batting_hand": "right"},
            non_striker={"name": "Tanzid Hasan", "balls_faced": 0, "batting_hand": "left"},
            bowler={"name": "K Rabada", "bowling_style": "RF"},
            team_a_batting=True,
            p0_pre_match=20.1,
            previous_p_team_a=20.1,
            dugout_players=[],
            bowlers_list=[],
            match_format="T20I",
            live_pitch_type="balanced",
            team_a="BAN",
            team_b="SA",
        )
        self.assertEqual(res0["p_team_a"], 20.1)
        self.assertEqual(res0["p_team_b"], 79.9)

        w1_early = detect_and_predict_weather_impact(
            match_format="T20I",
            venue_id="east_london",
            rain_probability_pct=20.0,
            current_score=32,
            current_wickets=1,
            current_overs=4.2,
            current_innings=1,
        )
        self.assertIsNone(w1_early["limited_overs_dls"]["live_dls_par_score"])
        self.assertFalse(w1_early["limited_overs_dls"]["first_innings_dls_active"])
        self.assertIsNone(w1_early["limited_overs_dls"]["dls_target_projection"]["revised_dls_target"])

        w1_active = detect_and_predict_weather_impact(
            match_format="T20I",
            venue_id="east_london",
            rain_probability_pct=20.0,
            current_score=100,
            current_wickets=2,
            current_overs=12.0,
            current_innings=1,
        )
        self.assertIsNone(w1_active["limited_overs_dls"]["live_dls_par_score"])
        self.assertIsNone(w1_active["limited_overs_dls"]["live_dls_lead_differential"])
        self.assertTrue(w1_active["limited_overs_dls"]["first_innings_dls_active"])
        self.assertGreater(w1_active["limited_overs_dls"]["dls_target_projection"]["revised_dls_target"], 100)

        w1_odi = detect_and_predict_weather_impact(
            match_format="ODI",
            venue_id="east_london",
            rain_probability_pct=20.0,
            current_score=140,
            current_wickets=3,
            current_overs=25.0,
            current_innings=1,
        )
        self.assertTrue(w1_odi["limited_overs_dls"]["first_innings_dls_active"])
        self.assertGreater(w1_odi["limited_overs_dls"]["dls_target_projection"]["revised_dls_target"], 140)
        self.assertIsNone(w1_odi["limited_overs_dls"]["live_dls_par_score"])

    def test_admin_endpoints_require_auth(self):
        from fastapi.testclient import TestClient
        from backend.main import app

        client = TestClient(app)
        unauth = client.post("/api/simulator/reset")
        self.assertEqual(unauth.status_code, 401)
        unauth_sub = client.post(
            "/api/matches/m_nz_ind_2026_test_2/concussion-sub",
            json={"team_id": "IND", "injured_player_id": "p1", "substitute_player_id": "p2", "reason": "test"},
        )
        self.assertEqual(unauth_sub.status_code, 401)
        wrong_auth = client.post("/api/scraper/sync", headers={"X-Admin-Auth": "bad:creds"})
        self.assertEqual(wrong_auth.status_code, 401)

    def test_resolve_venue_from_text_does_not_misclassify_oval_grounds_as_the_oval(self):
        from backend.scraper.providers.cricapi_provider import CricApiSquadProvider

        p = CricApiSquadProvider(api_key="test", fallback_key="test")
        self.assertEqual(p.resolve_venue_from_text("Manuka Oval, Canberra"), "canberra")
        self.assertEqual(p.resolve_venue_from_text("Adelaide Oval, Adelaide"), "adelaide")
        self.assertEqual(p.resolve_venue_from_text("Kensington Oval, Bridgetown"), "kensington_oval")
        self.assertEqual(p.resolve_venue_from_text("Buffalo Park, East London"), "east_london")
        self.assertEqual(p.resolve_venue_from_text("Kennington Oval, London"), "the_oval")
        self.assertEqual(p.resolve_venue_from_text("The Oval, London"), "the_oval")

    def test_t20i_innings2_early_collapse_not_inverted_on_flat_pitch(self):
        from backend.engine.stage4_live import calculate_stage4_live, evaluate_quality_resource_tanks

        tanks = evaluate_quality_resource_tanks(
            wickets=2,
            dugout_players=[{"bat_score": 60}] * 6,
            bowlers=[{"bowl_score": 70}] * 4,
            overs_bowled=2.33,
            match_format="T20I",
            current_innings=2,
            live_pitch_type="flat",
            team_a_batting=False,
        )
        self.assertGreaterEqual(tanks["bowling_quality_mult"], 0.85)
        self.assertFalse(tanks["death_bowlers_exhausted"])

        res = calculate_stage4_live(
            match_format="T20I",
            innings=2,
            score=3,
            wickets=2,
            overs=2,
            balls=2,
            target=165,
            innings_1_score=164,
            striker={},
            non_striker={},
            bowler={},
            team_a="AUS",
            team_b="ENG",
            team_a_batting=False,
            p0_pre_match=55.0,
            previous_p_team_a=45.0,
            live_pitch_type="flat",
            dugout_players=[{"bat_score": 60}] * 6,
            bowlers_list=[{"bowl_score": 70}] * 4,
        )
        self.assertGreater(res["p_team_a"], 65.0)
        self.assertLess(res["p_team_b"], 35.0)

    def test_cricapi_sync_live_t20i_innings2_does_not_fail_on_overs_vars(self):
        import asyncio
        import tempfile
        import aiosqlite
        from pathlib import Path
        from unittest.mock import patch
        from backend.database.db import init_db
        from backend.scraper.providers.cricapi_provider import CricApiSquadProvider

        async def _run():
            with tempfile.TemporaryDirectory() as tmpdir:
                db_path = Path(tmpdir) / "test_t20_sync.db"
                with patch("backend.database.db.DB_PATH", db_path):
                    await init_db()
                provider = CricApiSquadProvider(api_key="test_paid", fallback_key="test_free")
                provider._cached_live_scores = [
                    {
                        "cricapi_id": "c2978f95-2e4d-4e65-ae7e-b644f53c57e5",
                        "series_name": "England tour of Australia, 2026",
                        "team_a_code": "AUS",
                        "team_b_code": "ENG",
                        "team_a_name": "Australia [AUS]",
                        "team_b_name": "England [ENG]",
                        "team_a_score": {"runs": 164, "wickets": 10, "overs": 19, "balls": 4},
                        "team_b_score": {"runs": 29, "wickets": 5, "overs": 5, "balls": 3},
                        "raw_t1s": "164/10 (19.4)",
                        "raw_t2s": "29/5 (5.3)",
                        "status_text": "England need 136 runs in 87 balls",
                        "match_type": "t20",
                        "date_time_gmt": "2026-12-02T08:15:00",
                        "ms": "live",
                    }
                ]
                provider._cached_live_scores_time = 9999999999.0
                with patch.object(provider, "fetch_match_toss_and_venue", return_value={}):
                    async with aiosqlite.connect(str(db_path)) as conn:
                        conn.row_factory = aiosqlite.Row
                        updated = await provider.sync_live_senior_mens_matches(conn)
                        self.assertEqual(updated, ["m_cricapi_aus_eng_c2978f95-2e4d-4e"])
                        async with conn.execute("SELECT state, current_innings, current_score, current_wickets, p_team_a, p_team_b FROM matches WHERE id = ?", (updated[0],)) as cur:
                            row = dict(await cur.fetchone())
                        self.assertEqual(row["state"], "LIVE_BALL_BY_BALL")
                        self.assertEqual(row["current_innings"], 2)
                        self.assertEqual(row["current_score"], 29)
                        self.assertEqual(row["current_wickets"], 5)
                        self.assertGreater(row["p_team_a"], 75.0)
                        self.assertLess(row["p_team_b"], 25.0)
                        async with conn.execute("SELECT innings, over, ball, score_after, wickets_after, p_team_a_after, wpa FROM match_deliveries WHERE match_id = ?", (updated[0],)) as dcur:
                            drows = [dict(r) for r in await dcur.fetchall()]
                        self.assertEqual(len(drows), 1)
                        self.assertEqual((drows[0]["innings"], drows[0]["over"], drows[0]["ball"], drows[0]["score_after"], drows[0]["wickets_after"]), (2, 5, 3, 29, 5))

                        # Lagged CricAPI update (5.1, 23/5) must NOT regress DB back from 5.3 (29/5)
                        provider._cached_live_scores[0]["team_b_score"] = {"runs": 23, "wickets": 5, "overs": 5, "balls": 1}
                        provider._cached_live_scores[0]["raw_t2s"] = "23/5 (5.1)"
                        await provider.sync_live_senior_mens_matches(conn)
                        async with conn.execute("SELECT current_score, current_overs, current_balls FROM matches WHERE id = ?", (updated[0],)) as cur2:
                            r2 = dict(await cur2.fetchone())
                        self.assertEqual((r2["current_score"], r2["current_overs"], r2["current_balls"]), (29, 5, 3))

        asyncio.run(_run())

    def test_team_recent_results_updates_rolling_form_and_bilateral_h2h(self):
        import asyncio
        import tempfile
        import aiosqlite
        from pathlib import Path
        from unittest.mock import patch
        from backend.database.db import init_db
        from backend.engine import cricsheet_pitch_intelligence as cpi

        async def _run():
            orig_cache = dict(cpi.TEAM_RECENT_RESULTS_CACHE)
            try:
                with tempfile.TemporaryDirectory() as tmpdir:
                    db_path = Path(tmpdir) / "test_recent_form.db"
                    with patch("backend.database.db.DB_PATH", db_path):
                        await init_db()
                    async with aiosqlite.connect(str(db_path)) as conn:
                        for i in range(5):
                            await cpi.record_completed_match_result_async(
                                conn=conn,
                                match_id=f"m_test_aus_eng_{i}",
                                match_format="T20I",
                                team_a_id="AUS",
                                team_b_id="ENG",
                                winning_team_id="AUS" if i < 4 else "ENG",
                                result_description="Australia won" if i < 4 else "England won",
                                match_date=f"2026-11-0{i + 1}",
                                source="unit_test",
                            )
                        await conn.commit()

                    aus_form = cpi.get_team_rolling_momentum("AUS", "T20I")
                    eng_form = cpi.get_team_rolling_momentum("ENG", "T20I")
                    self.assertEqual(aus_form["recent_l5_win_pct"], 0.8)
                    self.assertEqual(eng_form["recent_l5_win_pct"], 0.2)
                    self.assertEqual(aus_form["streak"], "L1")
                    self.assertEqual(eng_form["streak"], "W1")

                    h2h = cpi.get_international_h2h("AUS", "ENG", "T20I")
                    self.assertGreater(h2h["last_3yr_win_pct_a"], 0.7)
                    self.assertLess(h2h["last_3yr_win_pct_b"], 0.3)
            finally:
                cpi.TEAM_RECENT_RESULTS_CACHE = orig_cache

        asyncio.run(_run())

    def test_dls_t20i_and_odi_first_innings_target_and_second_innings_par_accuracy(self):
        from backend.engine.weather_intelligence import calculate_live_dls_par_score, detect_and_predict_weather_impact

        # T20I 2nd innings: AUS 164, ENG 75/6 at 12.0 ov -> R1=56.6%, R2_rem(8,6)=16.24% -> Par=floor(164*40.36/56.6)=116
        par_t20 = calculate_live_dls_par_score(
            first_innings_score=164,
            current_second_innings_overs=12.0,
            current_wickets_lost=6,
            total_scheduled_overs_team_2=20.0,
            first_innings_scheduled_overs=20.0,
            g50_par=245,
        )
        self.assertEqual(par_t20, 116)

        # Decimal overs conversion for 12.3 (12.5 ov) vs 12.0 ov
        w_t20_12_3 = detect_and_predict_weather_impact(
            match_format="T20I",
            venue_id="canberra",
            rain_probability_pct=10.0,
            first_innings_score=164,
            current_score=78,
            current_wickets=6,
            current_overs=12.3,
            current_innings=2,
        )
        # 12.5 ov used -> 7.5 ov left -> R2_rem(7.5, 6)=15.5 -> R2_used=41.1 -> floor(164*41.1/56.6)=119
        self.assertEqual(w_t20_12_3["limited_overs_dls"]["live_dls_par_score"], 119)

        # 1st innings T20I at 5.0 ov: 45/1 -> R1_used = 56.6 - R(15,1)=12.8%, R2(5,0)=17.2% -> Target = 45 + floor((17.2-12.8)*2.45) + 1 = 56
        w1_t20 = detect_and_predict_weather_impact(
            match_format="T20I",
            venue_id="canberra",
            rain_probability_pct=50.0,
            current_score=45,
            current_wickets=1,
            current_overs=5.0,
            current_innings=1,
        )
        self.assertTrue(w1_t20["limited_overs_dls"]["first_innings_dls_active"])
        self.assertEqual(w1_t20["limited_overs_dls"]["dls_target_projection"]["revised_dls_target"], 56)

        # 1st innings ODI at 20.0 ov: 110/2 -> R1_used = 100.0 - R(30,2)=33.3%, R2(20,0)=56.6% -> Target = 110 + floor((56.6-33.3)*2.45) + 1 = 168
        w1_odi = detect_and_predict_weather_impact(
            match_format="ODI",
            venue_id="canberra",
            rain_probability_pct=50.0,
            current_score=110,
            current_wickets=2,
            current_overs=20.0,
            current_innings=1,
        )
        self.assertTrue(w1_odi["limited_overs_dls"]["first_innings_dls_active"])
        self.assertEqual(w1_odi["limited_overs_dls"]["dls_target_projection"]["revised_dls_target"], 168)

    def test_t20i_chase_monotonic_across_rrr_10_boundary(self):
        from backend.engine.stage4_live import run_live_vectorized_monte_carlo

        # At 3.5 ov (62/0, RRR=10.14 > 10.0) vs 4.0 ov (68/0 after a 6, RRR=9.88 <= 10.0),
        # hitting a six must increase (never crash) the chasing team's win probability.
        r_before = run_live_vectorized_monte_carlo(
            innings=2, current_score=62, current_wickets=0, current_overs=3, current_balls=5,
            target_runs=226, innings_1_score=225, p0_pre_match=45.0, team_a_batting=False,
            team_a="NZ", team_b="IND", n_sims=3000, match_format="T20I", live_pitch_type="flat",
        )
        r_after = run_live_vectorized_monte_carlo(
            innings=2, current_score=68, current_wickets=0, current_overs=4, current_balls=0,
            target_runs=226, innings_1_score=225, p0_pre_match=45.0, team_a_batting=False,
            team_a="NZ", team_b="IND", n_sims=3000, match_format="T20I", live_pitch_type="flat",
        )
        self.assertGreaterEqual(r_after[1], r_before[1])
        self.assertLess(abs(r_after[1] - r_before[1]), 15.0)

    def test_stage4_calibrator_portable_without_sklearn_instances(self):
        from backend.engine.stage4_calibrator import (
            invalidate_stage4_calibrator_cache,
            load_stage4_calibrator,
            predict_innings1_calibrated,
            predict_innings2_chase_calibrated,
        )

        invalidate_stage4_calibrator_cache()
        bundle = load_stage4_calibrator(force_reload=True)
        self.assertIsNotNone(bundle)
        for fmt in ("T20I", "ODI", "TEST"):
            fmt_b = bundle.get(fmt, {})
            for phase in ("early", "mid_late", "chase"):
                exp_b = fmt_b.get(phase)
                if not isinstance(exp_b, dict):
                    continue
                for k, v in exp_b.items():
                    mod = getattr(type(v), "__module__", "")
                    self.assertFalse(
                        mod.startswith("sklearn"),
                        f"{fmt}.{phase}.{k} contains pickled sklearn object ({mod}); Render has no scikit-learn",
                    )
        r1 = predict_innings1_calibrated(
            fmt="T20I", score=46, wickets=0, overs_f=4.0, p0_bat_dec=0.26,
            bat_team="NZ", bowl_team="IND", venue_name="Hagley Oval, Christchurch", live_pitch_type="flat",
        )
        r2 = predict_innings2_chase_calibrated(
            fmt="T20I", score=72, wickets=0, overs_f=4.1667, target=226, inn1_score=225,
            p0_chase_dec=0.74, chase_team="IND", defend_team="NZ", venue_name="Hagley Oval, Christchurch", live_pitch_type="flat",
        )
        self.assertIsNotNone(r1)
        self.assertIsNotNone(r2)

    def test_t20i_chase_smoothness_at_4_1_and_12_3(self):
        from backend.engine.stage4_live import calculate_stage4_live, run_live_vectorized_monte_carlo

        mc_4_1 = run_live_vectorized_monte_carlo(
            innings=2, current_score=72, current_wickets=0, current_overs=4, current_balls=1,
            target_runs=226, innings_1_score=225, p0_pre_match=25.2, team_a_batting=False,
            team_a="NZ", team_b="IND", n_sims=3000, match_format="T20I", live_pitch_type="flat",
            is_day_night=True, dew_factor=0.35,
        )
        mc_12_3 = run_live_vectorized_monte_carlo(
            innings=2, current_score=140, current_wickets=4, current_overs=12, current_balls=3,
            target_runs=226, innings_1_score=225, p0_pre_match=25.2, team_a_batting=False,
            team_a="NZ", team_b="IND", n_sims=3000, match_format="T20I", live_pitch_type="flat",
            is_day_night=True, dew_factor=0.35,
        )
        self.assertGreaterEqual(mc_4_1[0], 1.5)
        self.assertLessEqual(mc_4_1[1], 98.5)
        self.assertGreaterEqual(mc_12_3[1], 4.0)

        full_4_1 = calculate_stage4_live(
            match_format="T20I", innings=2, score=72, wickets=0, overs=4, balls=1,
            target=226, innings_1_score=225, striker={"name": "SV Samson"}, non_striker={"name": "Abhishek Sharma"},
            bowler={"name": "MJ Henry"}, dugout_players=[], bowlers_list=[], team_a="NZ", team_b="IND",
            team_a_batting=False, p0_pre_match=25.2, previous_p_team_a=20.0, live_pitch_type="flat",
            venue_name="Hagley Oval, Christchurch", historical_venue_par=156.0, is_day_night=True, is_progress_step=True,
        )
        self.assertGreater(full_4_1["p_team_b"], 65.0)
        self.assertLess(full_4_1["p_team_b"], 96.0)

    def test_stage4_anti_cliff_and_non_wicket_continuity(self):
        from backend.engine.stage4_calibrator import predict_innings1_calibrated
        from backend.engine.stage4_live import calculate_stage4_live, evaluate_quality_resource_tanks

        # 1. Smooth rem_tbl across 0.45 (9.0->9.1) and 0.65 (13.0->13.1) midpoints
        for ov1, ov2, sc1, wk1 in ((9.0, 9 + 1 / 6.0, 86, 2), (13.0, 13 + 1 / 6.0, 133, 3)):
            c1 = predict_innings1_calibrated(
                fmt="T20I", score=sc1, wickets=wk1, overs_f=ov1, p0_bat_dec=0.252,
                bat_team="NZ", bowl_team="IND", venue_name="Hagley Oval, Christchurch", live_pitch_type="flat",
            )
            c2 = predict_innings1_calibrated(
                fmt="T20I", score=sc1 + 1, wickets=wk1, overs_f=ov2, p0_bat_dec=0.252,
                bat_team="NZ", bowl_team="IND", venue_name="Hagley Oval, Christchurch", live_pitch_type="flat",
            )
            self.assertLessEqual(abs(c2["proj_score"] - c1["proj_score"]), 4)
            self.assertLessEqual(abs(c2["p_bat_win"] - c1["p_bat_win"]), 0.025)

        # 2. Named bowlers without overs/quota telemetry must not trigger death_bowlers_exhausted
        tanks_192 = evaluate_quality_resource_tanks(
            wickets=6, dugout_players=[{"name": "B Kumar", "role": "bowler"}] * 3,
            bowlers=[{"name": "AF Milne", "role": "bowler"}, {"name": "NG Smith", "role": "bowler"}],
            overs_bowled=19 + 2 / 6.0, match_format="T20I", current_innings=2,
        )
        self.assertFalse(tanks_192["death_bowlers_exhausted"])

        # 3. Over-1 bridge and non-wicket 1-ball step bounds
        r01 = calculate_stage4_live(
            innings=1, score=0, wickets=0, overs=0, balls=1, target=0,
            striker={"name": "A"}, non_striker={"name": "B"}, bowler={"name": "C"},
            dugout_players=[], bowlers_list=[], team_a="NZ", team_b="IND", team_a_batting=True,
            p0_pre_match=25.2, previous_p_team_a=25.2, match_format="T20I", live_pitch_type="flat",
            prev_innings=1, prev_score=0, prev_wickets=0, prev_overs=0, prev_balls=0, is_progress_step=True,
        )
        self.assertLessEqual(abs(r01["p_team_a"] - 25.2), 2.5)

        r182 = calculate_stage4_live(
            innings=2, score=210, wickets=6, overs=18, balls=2, target=226, innings_1_score=225,
            striker={"name": "Nithish Kumar Reddy", "role": "all_rounder"},
            non_striker={"name": "Naman Dhir", "role": "bowler"},
            bowler={"name": "AF Milne", "role": "bowler"},
            dugout_players=[{"name": "B Kumar", "role": "bowler"}, {"name": "Arshdeep Singh", "role": "bowler"}],
            bowlers_list=[{"name": "AF Milne", "role": "bowler"}],
            team_a="NZ", team_b="IND", team_a_batting=False, p0_pre_match=25.2, previous_p_team_a=50.5,
            match_format="T20I", live_pitch_type="flat", venue_name="Hagley Oval, Christchurch",
            prev_innings=2, prev_score=210, prev_wickets=6, prev_overs=18, prev_balls=1, is_progress_step=True,
        )
        self.assertLessEqual(abs(r182["p_team_a"] - 50.5), 5.6)

        r193 = calculate_stage4_live(
            innings=2, score=224, wickets=6, overs=19, balls=3, target=226, innings_1_score=225,
            striker={"name": "Nithish Kumar Reddy", "role": "all_rounder"},
            non_striker={"name": "Naman Dhir", "role": "bowler"},
            bowler={"name": "AF Milne", "role": "bowler"},
            dugout_players=[{"name": "B Kumar", "role": "bowler"}],
            bowlers_list=[{"name": "AF Milne", "role": "bowler"}],
            team_a="NZ", team_b="IND", team_a_batting=False, p0_pre_match=25.2, previous_p_team_a=22.4,
            match_format="T20I", live_pitch_type="flat", venue_name="Hagley Oval, Christchurch",
            prev_innings=2, prev_score=223, prev_wickets=6, prev_overs=19, prev_balls=2, is_progress_step=True,
        )
        self.assertLessEqual(r193["p_team_a"] - 22.4, 1.6)


if __name__ == "__main__":
    unittest.main()
